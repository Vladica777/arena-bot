"""level-start countdown pre-key.

Live (v16.2 clean set + v16.4): every level starts with an "Incepe in 3 / 2 / 1" countdown and a "Go!" banner over
a DIMMED board. The flames start moving with "Go!" (~0.5 s before the first clear frame: at that frame they are
already 2-2.5 cells from their corner homes), but the production recogniser finds no player on the dimmed board,
so the bot's first key went out 0.11-0.21 s after the first clear frame and the player moved ~0.45 s after it,
i.e. ~0.95 s after the flames. The L5 level-start rush caused 18 of 69 deaths.

The dimmed board is perfectly readable at cell level (walls, dots, orbs, flames at home, the player ring). This
module reads it with cell aggregates that do not depend on the overlay's exact colour:

* geometry: the production lattice finder (``iqos_maze.find_maze_grid``) on the raw frame, else on a frame whose
  two brightness modes (path background / wall squares) are stretched to the clear-board levels;
* dimmed: the median wall-square brightness is below ``DIM_WALL_V`` (clear boards ~93, countdown ~66) and no
  near-white pixel exists outside the central text box (clear boards always show white dots);
* walls: 2-means split of the per-cell mean brightness (the wall squares are the bright mode);
* overlay text (bright, not dimmed) marks its cells as occluded; votes are accumulated over the countdown frames
  of the same board (the "3/2/1/Go!" glyphs cover different cells);
* player: the open cell with the most cyan pixels (the ring is much larger than an orb);
* flames: open cells with many saturated warm/purple pixels; dots/orbs: small bright centred blobs.

``CountdownPrekey.offer`` turns a readable countdown board into a first-move decision with its OWN planner
instance (the controller's planner and tracker are untouched) and repeats the key every ``REPEAT_S``. Nothing
here is called on a recognised (clear) frame: the runtime only offers frames on which the probe found no state.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

SHOT_Q = 70                # recorder shot JPEG quality (decision_rec.SHOT_Q)
SHOT_W = 384               # recorder shot width (capture / 4): the scale the reader was validated on
DIM_WALL_V = 80.0          # median V of wall squares: clear ~93, dimmed countdown ~66 (rec shots)
TEXT_V = 172               # overlay text is NOT dimmed (caption white ~235, digits cyan V~206); the dimmed board cannot exceed 0.6*255+12 = 165
CLEAR_PATH_V, CLEAR_WALL_V = 53.0, 93.0
WHITE_V, WHITE_S = 185, 60  # clear-board dot white (dimmed dots stay far below)
# cell features (fraction of the cell's pixels > its 30th percentile + 15 V), from 39 countdown boards (rec shots):
# orb elev .12-.16 / cyan .00-.16; dot elev .06-.11 / cyan 0; flame warm .26 median
PLAYER_RING = 0.07         # annulus-minus-centre cyan: player .077-.28, best other open cell <= .078 (1/4-res shots)
PLAYER_MARGIN = 1.6
ORB_CYAN = 0.05
DOT_ELEV = 0.045
FLAME_WARM = 0.08
WALL_ELEV_MAX = 0.10      # wall squares: elev 0 (p95) -- a sprite on a cell makes it open


@dataclass
class DimRead:
    cols: int
    rows: int
    walls: frozenset
    occluded: frozenset
    player: tuple | None
    flames: frozenset
    pellets: frozenset
    orbs: frozenset
    wall_v: float
    geo: object = None
    votes: dict = field(default_factory=dict)


def _hsv(arr):
    import cv2
    return cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)


def _geometry(arr):
    from .iqos_maze import find_maze_grid
    geo = find_maze_grid(arr)
    if geo is not None:
        return geo
    # Dimmed walls sit at the production wall-brightness floor (live ~63-66 vs WALL_V_MIN 62): map the two
    # brightness modes of the board area (path background / wall squares) to the clear-board levels on a GREY
    # image (the dim overlay is tinted) and retry the same lattice finder.
    h, w = arr.shape[:2]
    v = arr.max(axis=2)
    box = v[int(h * .15):int(h * .9), int(w * .1):int(w * .9)].ravel()
    box = box[(box > 8) & (box < TEXT_V)].astype(np.float32)
    if box.size < 200:
        return None
    lo, hi = float(np.percentile(box, 20)), float(np.percentile(box, 80))
    for _ in range(8):
        if hi - lo < 3:
            return None
        thr = (lo + hi) / 2.0
        a_, b_ = box[box < thr], box[box >= thr]
        if not a_.size or not b_.size:
            return None
        lo, hi = float(np.median(a_)), float(np.median(b_))
    if hi - lo < 6:
        return None
    k = (CLEAR_WALL_V - CLEAR_PATH_V) / (hi - lo)
    g = np.clip((v.astype(np.float32) - lo) * k + CLEAR_PATH_V, 0, 255).astype(np.uint8)
    return find_maze_grid(np.repeat(g[..., None], 3, axis=2))


LAST_WHY = ''


def _none(why):
    global LAST_WHY
    LAST_WHY = why
    return None


def read_dim_board(rgb, prev: DimRead | None = None) -> DimRead | None:
    """Cell-level reading of a dimmed countdown board, or None (not a dimmed board / unreadable)."""
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return _none('not an image')
    arr = np.ascontiguousarray(arr[..., :3].astype(np.uint8))
    geo = _geometry(arr)
    if geo is None or geo.cols < 9 or geo.rows < 7:
        return _none('no lattice')
    hsv = _hsv(arr)
    H, S, V = hsv[..., 0].astype(np.int16), hsv[..., 1].astype(np.int16), hsv[..., 2].astype(np.int16)
    cols, rows = geo.cols, geo.rows
    px, py = geo.pitch_x, geo.pitch_y
    mean_v = np.zeros((rows, cols), np.float32)
    text = np.zeros((rows, cols), bool)
    elev = np.zeros((rows, cols), np.float32)   # pixels clearly brighter than the cell's own background
    cyan = np.zeros((rows, cols), np.float32)   # ... of them cyan (player ring, orbs)
    warm = np.zeros((rows, cols), np.float32)   # ... of them red/orange/purple (flames)
    ring = np.zeros((rows, cols), np.float32)   # annulus minus centre cyan (player ring > 0, orb < 0)
    ih, iw = V.shape
    for r in range(rows):
        y0, y1 = geo.y + r * py, geo.y + (r + 1) * py
        cy0, cy1 = int(round(y0 + .2 * py)), int(round(y1 - .2 * py))
        ry0, ry1 = int(round(y0 + .05 * py)), int(round(y1 - .05 * py))
        for c in range(cols):
            x0, x1 = geo.x + c * px, geo.x + (c + 1) * px
            cx0, cx1 = int(round(x0 + .2 * px)), int(round(x1 - .2 * px))
            rx0, rx1 = int(round(x0 + .05 * px)), int(round(x1 - .05 * px))
            if ry0 < 0 or rx0 < 0 or ry1 > ih or rx1 > iw or cy1 <= cy0 or cx1 <= cx0:
                text[r, c] = True
                continue
            vr = V[ry0:ry1, rx0:rx1]
            sr = S[ry0:ry1, rx0:rx1]
            hr = H[ry0:ry1, rx0:rx1]
            mean_v[r, c] = float(np.median(V[cy0:cy1, cx0:cx1]))
            text[r, c] = bool((vr > TEXT_V).any())
            el = vr > float(np.percentile(vr, 30)) + 15
            elev[r, c] = float(el.mean())
            cy = el & (hr >= 78) & (hr <= 102) & (sr > 40)
            cyan[r, c] = float(cy.mean())
            # the player is a RING (hollow), an orb a small filled disc: cyan in the annulus vs the centre
            hh, ww = cy.shape
            yy, xx = np.mgrid[0:hh, 0:ww]
            rr = np.hypot((yy + .5) / hh - .5, (xx + .5) / ww - .5)
            ann = (rr >= .2) & (rr <= .48)
            ring[r, c] = float(cy[ann].mean()) - float(cy[rr < .14].mean() if (rr < .14).any() else 0.0)
            warm[r, c] = float((el & ((hr <= 20) | (hr >= 125)) & (sr > 50)).mean())
    # cells next to overlay text carry its anti-aliased halo: they do not vote this frame
    halo = text.copy()
    halo[1:, :] |= text[:-1, :]
    halo[:-1, :] |= text[1:, :]
    halo[:, 1:] |= text[:, :-1]
    halo[:, :-1] |= text[:, 1:]
    vis = ~halo
    if vis.sum() < 0.6 * rows * cols:
        return _none('overlay text covers >40% of cells')
    vals = mean_v[vis]
    lo, hi = float(np.percentile(vals, 10)), float(np.percentile(vals, 90))
    if hi - lo < 4:
        return _none('flat cells')
    thr = (lo + hi) / 2.0
    for _ in range(6):                       # 2-means on the visible cells
        a, b = vals[vals < thr], vals[vals >= thr]
        if not a.size or not b.size:
            return _none('no wall/path split')
        nt = (float(a.mean()) + float(b.mean())) / 2.0
        if abs(nt - thr) < 0.25:
            break
        thr = nt
    wall_v = float(np.median(vals[vals >= thr]))
    if wall_v >= DIM_WALL_V:
        return _none('bright walls (clear board)')                          # bright wall squares: a clear board, not the countdown
    # no clear-board white dots outside the central text box
    by0, by1 = int(round(geo.y)), int(round(geo.y + rows * py))
    bx0, bx1 = int(round(geo.x)), int(round(geo.x + cols * px))
    tb = np.zeros_like(V, bool)
    tb[max(by0, 0):by1, max(bx0, 0):bx1] = True
    ty0, ty1 = int(round(geo.y + rows * py * .25)), int(round(geo.y + rows * py * .65))
    tx0, tx1 = int(round(geo.x + cols * px * .25)), int(round(geo.x + cols * px * .75))
    tb[max(ty0, 0):ty1, max(tx0, 0):tx1] = False
    white = (V >= WHITE_V) & (S <= WHITE_S) & tb
    if white.sum() > max(3, 2e-4 * tb.sum()):
        return _none('white dots (clear board)')
    flame_now = warm >= FLAME_WARM
    wall_now = (mean_v >= thr) & vis & ~flame_now & (elev < WALL_ELEV_MAX)   # wall squares are flat
    votes = dict(prev.votes) if (prev is not None and (prev.cols, prev.rows) == (cols, rows)) else {}
    for r in range(rows):
        for c in range(cols):
            if vis[r, c]:
                w, n = votes.get((c, r), (0, 0))
                votes[(c, r)] = (w + int(wall_now[r, c]), n + 1)
    walls = frozenset(cr for cr, (w, n) in votes.items() if n and w * 2 > n)
    occluded = frozenset((c, r) for r in range(rows) for c in range(cols) if (c, r) not in votes)
    walls = walls | occluded                 # never seen: blocked (conservative)
    open_cells = [(c, r) for r in range(rows) for c in range(cols) if (c, r) not in walls and vis[r, c]]
    player = None
    if open_cells:
        ranked = sorted(open_cells, key=lambda cr: -ring[cr[1], cr[0]])
        best = ranked[0]
        b_r = float(ring[best[1], best[0]])
        sec = ranked[1] if len(ranked) > 1 else None
        s_r = float(ring[sec[1], sec[0]]) if sec is not None else 0.0
        # the player sometimes waits half-way between two cells (ring split over both): an ADJACENT runner-up
        # does not make the reading ambiguous; any other strong runner-up does
        adjacent = sec is not None and abs(sec[0] - best[0]) + abs(sec[1] - best[1]) == 1
        if b_r >= PLAYER_RING and (b_r >= PLAYER_MARGIN * max(s_r, 0.0) or adjacent):
            player = best
    flames = frozenset(cr for cr in open_cells if warm[cr[1], cr[0]] >= FLAME_WARM and cr != player)
    pellets, orbs = set(), set()
    for (c, r) in open_cells:
        if (c, r) == player or (c, r) in flames:
            continue
        if elev[r, c] >= DOT_ELEV:
            (orbs if cyan[r, c] >= ORB_CYAN else pellets).add((c, r))
    rd = DimRead(cols, rows, walls, occluded, player, flames, frozenset(pellets), frozenset(orbs), wall_v,
                 geo, votes)
    return rd


def shot_domain(frame):
    """The capture as the recorder stores it (``frame[::4, ::4]``, JPEG q70): the reader's thresholds were fitted
    and validated on 2,074 recorded countdown shots and 5,394 other shots in exactly this form (~2 ms)."""
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return arr
    arr = arr[..., :3]
    if arr.shape[1] >= 1.5 * SHOT_W:
        ds = max(1, int(round(arr.shape[1] / SHOT_W)))
        arr = arr[::ds, ::ds]
    arr = np.ascontiguousarray(arr.astype(np.uint8))
    try:
        import cv2
        ok, buf = cv2.imencode('.jpg', arr[..., ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), SHOT_Q])
        if ok:
            return np.ascontiguousarray(cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1])
    except Exception:
        pass
    return arr


class CountdownPrekey:
    """First-move decision on a dimmed countdown board (see module docstring)."""
    REPEAT_S = 0.25          # repeat the same key (client throttle: same key >= 0.1 s apart)
    MIN_INTERVAL_S = 0.1     # analysis rate limit (~20 ms per read)
    MIN_FRAMES = 2           # consistent readings (same geometry and player cell) before the first key

    def __init__(self, planner_factory=None):
        self.planner_factory = planner_factory
        self.errors = 0
        self.keys = 0
        self.reads = 0
        self.reset()

    def reset(self):
        self.read = None
        self.consistent = 0
        self.planner = None
        self.board = None
        self.last_try = -1e9
        self.last_key = None          # (time, Direction)
        self.direction = None
        self.reason = ''

    def sent(self, direction, now):
        if self.direction is not None and direction is self.direction:
            self.last_key = (now, direction)
            self.keys += 1

    def _planner(self):
        if self.planner is None:
            if self.planner_factory is not None:
                self.planner = self.planner_factory()
            else:
                from .v14_planner import V14MazePlanner
                self.planner = V14MazePlanner()
        return self.planner

    def state_for(self, rd, now, wrap=True):
        from .maze import MazeState
        from .model import Direction
        return MazeState(rd.cols, rd.rows, rd.player, rd.pellets | rd.orbs, rd.walls, rd.flames,
                         Direction.RIGHT, wrap, now, bonuses=rd.orbs)

    def offer(self, frame, now=None, blocked_walls=None):
        """Decision (plan with ``retry`` set, never tracked) for this frame, or None."""
        from .controller import Decision
        now = time.monotonic() if now is None else now
        if now - self.last_try < self.MIN_INTERVAL_S:
            return self._repeat(now)
        self.last_try = now
        rd = read_dim_board(shot_domain(frame), self.read)
        if rd is None or rd.player is None:
            if rd is None:
                self.consistent = 0
            return None
        self.reads += 1
        if blocked_walls is not None and len(rd.walls ^ frozenset(blocked_walls)) <= 5:
            return None                      # the board we already play (not a new level's countdown)
        key = (rd.cols, rd.rows, rd.player)
        if self.board != key:
            self.board = key
            self.consistent = 0
            self.planner = None              # fresh planner per countdown board
            self.direction = None
        self.read = rd
        self.consistent += 1
        if self.consistent < self.MIN_FRAMES:
            return None
        state = self.state_for(rd, now)
        pl = self._planner()
        san = getattr(pl, 'sanitize', None)
        if san is not None:
            try:
                state = san(state, now)
            except Exception:
                pass
        plan = pl.choose(state)
        d = getattr(plan, 'direction', None)
        if d is None or not state.passable(state.neighbor(state.player, d)):
            return None
        self.direction = d
        self.reason = (getattr(plan, 'reason', '') or '')[:80]
        return self._repeat(now, force=True)

    def _repeat(self, now, force=False):
        from .controller import Decision
        from .model import Plan
        d = self.direction
        if d is None or self.read is None or self.read.player is None:
            return None
        if self.last_key is not None and self.last_key[1] is d and now - self.last_key[0] < self.REPEAT_S:
            return None
        if not force and self.consistent < self.MIN_FRAMES:
            return None
        rd = self.read
        nxt = (rd.player[0] + d.delta[0], rd.player[1] + d.delta[1])
        return Decision(Plan(d, (nxt,), self.reason), f"Countdown pre-key {d.value} from {rd.player}: {self.reason}",
                        True, retry=True, prekey=True)
