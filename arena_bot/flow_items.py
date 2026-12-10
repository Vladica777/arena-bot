"""IQOS Flow (Snake) bonus items: recognition features, values, effects and the target choice.

Items (game tutorial legend; effect names as the game sends them):

=================  ============================  ======================================================
kind               looks like                    effect
=================  ============================  ======================================================
``extra10``        purple hexagon, white "10"    +10 points
``extra50``        orange hexagon, white "50"    +50 points
``triple``         red hexagon, white "3x"       multiplies the current score by 3 at once
``shield``         teal helmet, black visor      walls do not kill: the snake wraps to the other side
``shrink``         teal scissors, grey blades    length halved
``speed``          orange lightning bolt         +50 % speed  (game: ``speedBoost``)
``freeze``         orange-red snowflake          the snake stops (game: ``slowDown``; ~5 s measured)
``barrier``        dark grey tile                static obstacle
=================  ============================  ======================================================

Measured on recorded rounds: one bonus item on the board at a time, spawned when food is eaten; an item
nobody takes disappears after ~5.5 s; the freeze lasted ~5 s; +10/+50 add exactly 10/50 to the HUD score; the
triple multiplies the HUD score by 3 at once (29 of 29 live pickups); the helmet lasted 3.3-8.4 s (board border
colour while it is active). Recognition uses colour and shape statistics only (no game artwork is
needed at run time).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from .model import Cell, Direction, GameState

ITEM_LIFETIME_S = 5.5         # measured: two untaken helmets vanished after 5.48 / 5.47 s
EFFECT_S = {"freeze": 5.0, "speed": 5.0, "triple": 5.0, "shield": 3.3}   # freeze, shield (shortest) measured
SHIELD_FROM_BORDER = True     # v5: wrap while the board border shows the helmet (kill switch: fixed window)
SHIELD_SAFE_S = 3.0           # wrap only this long after taking the helmet (shortest live helmet: 3.3 s)
SPEED_FACTOR = 1.5

# Points per item (food = 1). v3 valued ``triple`` at 3 (as if it tripled the next food); it really
# triples the score, so with ``TRIPLE_FROM_SCORE`` its value is 2 x the current score (``triple_value``).
VALUE = {"extra50": 50.0, "extra10": 10.0, "triple": 3.0, "shield": 0.5, "shrink": 0.5}
TRIPLE_FROM_SCORE = True      # kill switch: False = the v3 value 3
TRIPLE_MUST_TAKE = True       # v5: a triple reachable within its lifetime is always the target
TRIPLE_BANK_FOOD = True       # v5: ... unless the food lies on the way and the triple stays reachable in time
BANK_DETOUR = 2               # extra moves a food on the way may cost
TRIPLE_MARGIN_S = 0.6         # arrive at least this long before the triple's expected expiry
TAKEN_ON_PATH = True          # v5: an item whose cell is now under the snake's front was eaten (gap at pickup)
TAKEN_PATH_CELLS = 6
ITEM_GAP_KEEP = True          # v5: items that vanished for a moment stay targets (FLICKER_S)
FLICKER_S = 1.0               # an item seen again at the same cell within this time keeps its first sighting


def triple_value(score) -> float:
    """Points a triple adds now: 2 x the score (at least the v3 value)."""
    if not TRIPLE_FROM_SCORE or not isinstance(score, (int, float)) or score <= 0:
        return VALUE["triple"]
    return max(VALUE["triple"], 2.0 * float(score))
HARMLESS = frozenset(VALUE)                     # never treated as obstacles
AVOID = frozenset({"speed", "freeze", "barrier", "unknown"})


def classify_patch(rgb: np.ndarray, background) -> tuple[str, dict]:
    """Classify one cell-sized RGB patch (uint8, HxWx3) around an item.

    Returns ``(kind, features)``. Thresholds come from the game's own sprites blended on the board
    background and from the recorded live frames.
    """
    p = rgb.reshape(-1, 3).astype(np.int16)
    bg = np.asarray(background, dtype=np.int16)
    fg = np.abs(p - bg).max(1) > 18
    n = max(1, len(p))
    if fg.sum() < 0.04 * n:
        return "unknown", {"fg": float(fg.mean())}
    r, g, b = p[:, 0], p[:, 1], p[:, 2]
    mx, mn = p.max(1), p.min(1)
    cyan = fg & (b - r > 25) & (g - r > 25)
    dark = fg & (mx < 60)
    grey = fg & (mx - mn < 28) & (mx > bg.max() + 25)
    white = fg & (mn > 185)
    purple = fg & (b > r) & (r > g + 15) & (b - g > 45)
    orange = fg & (r > 170) & (g > 105) & (g < 175) & (b < 125) & (r - b > 80)
    red = fg & (r > 150) & (g < 105) & (r - g > 85)
    f = {k: float(v.sum()) / n for k, v in (("fg", fg), ("cyan", cyan), ("dark", dark), ("grey", grey),
                                            ("white", white), ("purple", purple), ("orange", orange),
                                            ("red", red))}
    h, w = rgb.shape[:2]
    ys, xs = np.nonzero(fg.reshape(h, w) & ~cyan.reshape(h, w)) if (fg & ~cyan).any() else (np.array([0]), np.array([0]))
    f["aspect"] = float((xs.max() - xs.min() + 1) / max(1, ys.max() - ys.min() + 1))
    if f["cyan"] >= 0.10 and f["dark"] >= 0.03:
        return "shield", f
    if f["cyan"] >= 0.06 and f["grey"] >= 0.03:
        return "shrink", f
    if f["purple"] >= 0.12:
        return "extra10", f
    # orange/red family: saturated pixels with red well above blue
    sat = fg & (mx - mn > 70) & (r > b + 60)
    f["sat"] = float(sat.sum()) / n
    if f["sat"] >= 0.12:
        q = p[sat]
        f["g_r"] = float((q[:, 1] / np.maximum(1, q[:, 0])).mean())
        f["b_r"] = float((q[:, 2] / np.maximum(1, q[:, 0])).mean())
        hexagon = f["white"] >= 0.02 or f["sat"] >= 0.5      # filled hexagon with white digits
        if hexagon:
            return ("extra50" if f["g_r"] >= 0.6 else "triple"), f
        if f["g_r"] >= 0.68:
            return "extra50", f
        # lightning: pure orange-red and narrower than tall; snowflake: square, a little blue
        return ("speed" if f["b_r"] < 0.12 or f["aspect"] < 0.9 else "freeze"), f
    if f["fg"] >= 0.7 and (mx[fg] < bg.max() - 20).mean() > 0.6 and (mx - mn)[fg].mean() < 25:
        return "barrier", f
    return "unknown", f


@dataclass
class ItemTracker:
    """Per-round item bookkeeping: first sighting (remaining lifetime), pickups and active effects."""

    first_seen: dict = field(default_factory=dict)      # cell -> (kind, t)
    effects: dict = field(default_factory=dict)         # kind -> until (monotonic)
    shield_since: Optional[float] = None
    taken: list = field(default_factory=list)           # (t, kind, cell)
    gone: dict = field(default_factory=dict)            # cell -> (kind, t_first, t_gone): recently vanished
    seen: list = field(default_factory=list)            # (t, kind, cell)
    new_events: list = field(default_factory=list)

    def update(self, state: GameState, items: dict, now: float) -> list:
        """``items``: cell -> kind seen this frame. Returns the kinds picked up by the head this frame."""
        picked = []
        head = state.snake[0] if state.snake else None
        for cell, kind in items.items():
            old = self.first_seen.get(cell)
            if old is None:
                back = self.gone.pop(cell, None)
                if back is not None and back[0] == kind and now - back[2] <= FLICKER_S:
                    self.first_seen[cell] = (kind, back[1])     # flicker: keep the original lifetime
                    continue
            if old is None or old[0] != kind:
                self.first_seen[cell] = (kind, now)
                self.seen.append((now, kind, cell))
                self.new_events.append({"ev": "item_kind", "kind": kind, "cell": list(cell)})
        for cell in list(self.first_seen):
            if cell in items:
                continue
            kind, t0 = self.first_seen.pop(cell)
            front = state.snake[:TAKEN_PATH_CELLS] if TAKEN_ON_PATH else ()
            if head is not None and (abs(head[0] - cell[0]) + abs(head[1] - cell[1]) <= 1 or cell in front):
                picked.append(kind)
                self.taken.append((now, kind, cell))
                if kind in EFFECT_S:
                    self.effects[kind] = now + EFFECT_S[kind]
                if kind == "shield":
                    self.shield_since = now
                self.new_events.append({"ev": "item_taken", "kind": kind, "cell": list(cell),
                                        "visible_s": round(now - t0, 2)})
            else:
                self.gone[cell] = (kind, t0, now)
                self.new_events.append({"ev": "item_expired", "kind": kind, "cell": list(cell),
                                        "visible_s": round(now - t0, 2)})
        for cell in [c for c, g in self.gone.items() if now - g[2] > FLICKER_S]:
            del self.gone[cell]
        for k, until in list(self.effects.items()):
            if now >= until:
                del self.effects[k]
        return picked

    def active(self, kind: str, now: float) -> bool:
        return self.effects.get(kind, -1.0) > now

    border: Optional["ShieldBorder"] = None          # v5: helmet state read from the board border

    def shield_wrap(self, now: float) -> bool:
        b = self.border
        if SHIELD_FROM_BORDER and b is not None and b.seen:
            # the border needs a helmet seen in this round (guards against other border changes)
            recent = ((self.shield_since is not None and now - self.shield_since < 12.0)
                      or any(k == "shield" and now - t < 12.0 for t, k, _c in self.seen[-8:]))
            return recent and b.wrap_ok()
        return self.shield_since is not None and now - self.shield_since < SHIELD_SAFE_S

    def remaining(self, cell: Cell, now: float) -> float:
        k = self.first_seen.get(cell)
        if k is None and cell in self.gone:
            return ITEM_LIFETIME_S - (now - self.gone[cell][1])
        return ITEM_LIFETIME_S - (now - k[1]) if k else ITEM_LIFETIME_S


def planning_items(state: GameState, items: dict, tracker: Optional[ItemTracker], now: float) -> dict:
    """This frame's items plus those that vanished less than FLICKER_S ago and are not under the snake."""
    gone = getattr(tracker, "gone", None)
    if not ITEM_GAP_KEEP or not gone:
        return items
    out = dict(items)
    body = set(state.snake)
    for cell, (kind, t0, tg) in gone.items():
        if cell in out or cell in body or now - tg > FLICKER_S:
            continue
        if ITEM_LIFETIME_S - (now - t0) > 0.3:
            out[cell] = kind
    return out


def planning_state(state: GameState, items: dict, tracker: Optional[ItemTracker], now: float,
                   wrap_ok: bool = True) -> GameState:
    """The state the planner sees: harmless items are not obstacles, walls wrap while the helmet is safe."""
    harmless = {c for c, k in items.items() if k in HARMLESS}
    obstacles = frozenset(c for c in state.obstacles if c not in harmless)
    wrap = state.wrap or bool(wrap_ok and tracker is not None and tracker.shield_wrap(now))
    if obstacles == state.obstacles and wrap == state.wrap:
        return state
    return replace(state, obstacles=obstacles, wrap=wrap)


def choose_target(state: GameState, items: dict, tracker: Optional[ItemTracker], now: float,
                  tick_s: float, dist, score=None) -> Optional[tuple]:
    """Best target by points per move: food (1 point) or a harmless item reachable before it expires.

    ``dist(cell)`` is the planner's BFS distance (moves) or None. Returns ``(cell, kind, value, moves)``
    or None to keep the plain food target.
    """
    if TRIPLE_MUST_TAKE:
        must = triple_target(state, items, tracker, now, tick_s, dist, score)
        if must is not None:
            return must if must != "bank" else None
    best = None
    for f in state.food:
        d = dist(f)
        if d is not None:
            v = 3.0 if (not TRIPLE_FROM_SCORE and tracker is not None and tracker.active("triple", now)) else 1.0
            cand = (v / (d + 1.0), f, "food", v, d)
            best = cand if best is None or cand[0] > best[0] else best
    fill = len(state.snake) / float(state.width * state.height)
    for cell, kind in items.items():
        if kind not in VALUE:
            continue
        v = VALUE[kind]
        if kind == "triple":
            v = triple_value(score)
        if kind == "shrink" and fill > 0.3:
            v = 4.0                     # cramped: halving the length is worth a detour
        d = dist(cell)
        if d is None:
            continue
        left = tracker.remaining(cell, now) if tracker is not None else ITEM_LIFETIME_S
        if d * tick_s > left - 0.4:
            continue                    # gone before we get there
        cand = (v / (d + 1.0), cell, kind, v, d)
        if best is None or cand[0] > best[0]:
            best = cand
    if best is None or best[2] == "food":
        return None
    return best[1:]


def triple_target(state: GameState, items: dict, tracker: Optional[ItemTracker], now: float, tick_s: float,
                  dist, score=None):
    """The nearest triple reachable before it expires: ``(cell, "triple", value, moves)``; ``"bank"`` when the
    food lies on the way (at most BANK_DETOUR extra moves) and the triple stays reachable after eating it;
    None when no triple is reachable in time."""
    best = None
    for cell, kind in items.items():
        if kind != "triple":
            continue
        d = dist(cell)
        if d is None:
            continue
        left = tracker.remaining(cell, now) if tracker is not None else ITEM_LIFETIME_S
        if d * tick_s > left - TRIPLE_MARGIN_S:
            continue
        if best is None or d < best[1]:
            best = (cell, d, left)
    if best is None:
        return None
    cell, d, left = best
    if TRIPLE_BANK_FOOD:
        for f in state.food:
            df = dist(f)
            if df is None or df == 0:
                continue
            via = df + abs(f[0] - cell[0]) + abs(f[1] - cell[1])
            if via <= d + BANK_DETOUR and (via + 1) * tick_s <= left - TRIPLE_MARGIN_S:
                return "bank"
    return (cell, "triple", triple_value(score), d)


def plan_with_items(fp, state: GameState, items: dict, tracker, now: float, tick_s: float, score=None):
    """The controller's item rule without the controller (offline grading): the best target by points per
    move, planned as the only target when the planner finds a tail-safe path to it, else the plain plan."""
    from collections import deque
    items = planning_items(state, items, tracker, now)
    st = planning_state(state, items, tracker, now)
    blocked = set(st.obstacles) | set(st.snake[:-1])
    dist = {st.snake[0]: 0}
    q = deque([st.snake[0]])
    while q:
        c = q.popleft()
        for d in Direction:
            n = st.neighbor(c, d)
            if n is None or n in dist or n in blocked:
                continue
            dist[n] = dist[c] + 1
            q.append(n)
    tgt = choose_target(st, items, tracker, now, tick_s, dist.get, score=score)
    if tgt is not None:
        choose_item = getattr(fp, "choose_item", None)
        if choose_item is not None:
            plan = choose_item(st, tgt[0])
            if plan.direction is not None and getattr(fp, "last_mode", None) in ("food", "ham", "ham_shortcut"):
                return plan
    return fp.choose(st)


# --------------------------------------------------------------------------- helmet from the board border

BORDER_STRIDE = 4             # live frames are sampled like the recorder's shots (every 4th pixel)
BORDER_PX = 2                 # outer ring of the sampled frame
BORDER_NORMAL_G = 125         # normal border: green-grey, mean ~(121, 149, 134), saturation ~45
BORDER_NORMAL_SAT = 25
BORDER_ENDING_G = (84.0, 96.0)    # helmet border phases (16 live helmets): grey G~103 sat~6 at the start,
BORDER_ENDING_SAT = 18.0          # dark G~78 sat~13, then G~89 sat~26 (alternating, then steady) for the
                                  # last 1.0-4.9 s


def border_colour(frame, stride: int = BORDER_STRIDE):
    """Mean colour and saturation of the outer ring of the captured board frame, or None."""
    try:
        a = np.asarray(frame)[::stride, ::stride, :3].astype(np.int16)
        if a.ndim != 3 or a.shape[0] < 3 * BORDER_PX or a.shape[1] < 3 * BORDER_PX:
            return None
        k = BORDER_PX
        ring = np.concatenate([a[:k].reshape(-1, 3), a[-k:].reshape(-1, 3), a[:, :k].reshape(-1, 3),
                               a[:, -k:].reshape(-1, 3)])
        mean = ring.mean(0)
        sat = float((ring.max(1) - ring.min(1)).mean())
        return (float(mean[0]), float(mean[1]), float(mean[2])), sat
    except Exception:
        return None


def border_phase(colour) -> Optional[str]:
    """"normal", "active" (helmet on), "ending" (helmet about to end) or None if unknown."""
    if colour is None:
        return None
    (_r, g, _b), sat = colour
    if g >= BORDER_NORMAL_G and sat >= BORDER_NORMAL_SAT:
        return "normal"
    if BORDER_ENDING_G[0] <= g <= BORDER_ENDING_G[1] and sat >= BORDER_ENDING_SAT:
        return "ending"
    return "active"


def border_active(colour) -> Optional[bool]:
    ph = border_phase(colour)
    return None if ph is None else ph != "normal"


@dataclass
class ShieldBorder:
    """Helmet state from the border colour: a real start, the ending phase and the end.

    The ending phase shows either as the G~89 shade or as the border blinking back to normal; the helmet is
    over once the border stays normal for ``END_HOLD_S``."""

    END_HOLD_S = 0.7
    active: bool = False
    since: Optional[float] = None
    ending: bool = False
    ending_since: Optional[float] = None
    normal_since: Optional[float] = None
    seen: bool = False                 # a border reading worked at least once
    runs: list = field(default_factory=list)   # (start, ending_since, end) of finished runs

    def update(self, frame, now: float, stride: int = BORDER_STRIDE) -> Optional[str]:
        ph = border_phase(border_colour(frame, stride))
        if ph is None:
            return None
        self.seen = True
        if ph != "normal":
            self.normal_since = None
            if not self.active:
                self.active, self.since, self.ending, self.ending_since = True, now, False, None
            if ph == "ending":
                self._end_phase(now)
        elif self.active:
            if self.normal_since is None:
                self.normal_since = now
                self._end_phase(now)            # a blink back to normal
            elif now - self.normal_since >= self.END_HOLD_S:
                self.runs.append((self.since, self.ending_since, self.normal_since))
                self.active, self.since, self.ending, self.ending_since = False, None, False, None
                self.normal_since = None
        return ph

    def _end_phase(self, now: float) -> None:
        if not self.ending:
            self.ending, self.ending_since = True, now

    def wrap_ok(self) -> bool:
        """Walls wrap: the helmet is on and its ending phase has not started (it starts >= 1 s before the end)."""
        return self.active and not self.ending
