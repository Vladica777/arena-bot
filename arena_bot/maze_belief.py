"""Persistent fire / effect belief for the IQOS Maze (v11 junction planner).

Observation memory ONLY. Nothing here invents a server rule; every number is
either an observed timestamp, a client render fact, or an explicit margin.

Facts used (sources:, now-power-adapter-
report.txt, whole-bot-ability-rules.txt):
  * effect durations are server-sent ("maze:powerActivated" {duration}); the
    client has no constants -> NO duration is assumed here, for any kind;
  * the client flickers affected fires 180 ms turquoise/normal during the LAST
    2000 ms of a freeze/flameHunter effect (render fact; conditional on the
    browser not using prefers-reduced-motion, which is not verified);
  * the recogniser labels a cyan flame edible only from its 2nd consecutive
    cyan frame (single cyan frame = lethal), and a normal-colour flame is
    lethal on that frame: inside a flicker the edible label toggles.

What the belief keeps
  * fire tracks for ALL colours (edible and lethal), identity across colour
    changes (greedy nearest match, <= 2 cells, <= ``max_gap`` s), heading and
    measured speed (cells/s) when the track moved;
  * per fire: edible run onset, and an EXPIRING latch set when an edible fire
    showed a lethal (normal) phase and came back edible within ``flicker_gap``
    -- the client's end-of-effect flicker.  The latch only REDUCES willingness
    to make contact; it never makes a fire edible.  It clears when the track is
    lost, stays lethal for ``settle_s`` (effect over) or stays edible for
    ``renew_s`` (a new effect started).  A SHORT lethal run on ONE fire while
    another fire stayed edible on every frame of it is a recogniser blip, not
    a flicker phase (the client recolours all frightened fires together): no
    latch (``_recogniser_blip``; the blip frames still report lethal);
  * effect episodes: {kind, onset, source} from a confirmed power icon that
    disappeared next to the player (consumed), and board recolouring (fires
    turned edible with no pickup seen -> kind "edible?"); expiry is "unknown"
    until observed (all edible fires gone / latch evidence).

Contact window (bounded uncertainty, see ``contact_window``)
  * steady edible (no flicker seen on this fire): the effect ends at least
    ``2.0 s`` after the flicker STARTS, and the flicker has not started ->
    remaining >= 2.0 - staleness.  CONDITIONAL on flicker being rendered and
    captured; documented as such (basis "no-flicker-yet").
  * expiring (latched): remaining ~= 2.0 - (now - flicker onset), lower bound
    minus staleness and margin (basis "flicker-onset").
  A fire is converted to LETHAL for every consumer (planner AND execution
  checks) when the player cannot reach it inside its lower bound
  (``sanitize``).  Far steady blues stay huntable: their flicker will warn
  >= 2 s before they turn, and the conversion then applies.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from typing import Optional

from .model import Cell, Direction

__all__ = ["MazeBelief", "FireTrack", "Effect"]

_DIRS = (Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT)

FLICKER_TAIL_S = 2.0        # client render fact: last 2000 ms of an effect flicker
FLICKER_PHASE_S = 0.18      # client render fact: 180 ms phases
STEADY_EVIDENCE_S = 0.36    # two 180 ms phases: a steady run this long (gap-free) proves "not flickering now"
GAP_FREE_S = 0.10           # capture gap allowed inside evidence windows (< one 180 ms phase)
STALENESS_S = 0.30         # capture + recognition + server/network staleness margin (not measured precisely)
CONTACT_MARGIN_S = 0.15     # extra margin before a predicted contact
# Per-fire recogniser blip (QUALITY 'SYNC' adjudication 08:31Z). Client fact (mazegame_split.js drawFire):
# the flicker texture is floor(sceneClock/180)%2 driven by ONE effect timer for every frightened fire, so a genuine
# normal-colour phase shows on EVERY edible fire on the SAME captured frame. The recogniser shows one unconfirmed-cyan
# (lethal) frame after any interruption of a single fire. A lethal run counts as a recogniser blip (no EXPIRING
# latch) only if it was short (< BLIP_MAX_FRAMES frames or < BLIP_MAX_S) AND another track was observed edible on
# every captured frame of it. Otherwise the latch logic is unchanged. Blip frames stay lethal (danger wins).
BLIP_MAX_FRAMES = 2
BLIP_MAX_S = 0.10
# speed hunt, MEASURED (live rec 20261207T122700077Z, 3 speed pickups): with the speed power-up the player
# moved 81-86 ms/cell vs 150-171 before/after (x1.86..1.99), and the fast pace lasted 6.2 s after the icon was
# consumed (two clean windows; the third consistent). The server sends the real duration (not visible to CV), so a
# speed effect is ENDED by the belief after SPEED_EFFECT_S (before: it stayed "active" until the level ended, 11-33 s).
# Consumers (controller tick rescale) also confirm/correct with measured motion.
SPEED_EFFECT_S = 6.2
SPEED_FACTOR = 1.9


@dataclass
class FireTrack:
    fid: int
    cells: frozenset
    pos: tuple                      # centroid (x, y), wrap-unaware for 1-2 cell groups
    colour: str                     # "edible" | "lethal"
    last_ts: float
    first_ts: float
    heading: Optional[Direction] = None
    speed: float = 0.0              # cells/s, EMA over intervals BETWEEN cell changes (0 = unknown/still)
    move_ts: Optional[float] = None         # time of the last observed cell change
    edible_since: Optional[float] = None    # onset of the current edible run (None while lethal)
    edible_last: Optional[float] = None     # last frame seen edible
    lethal_since: Optional[float] = None    # onset of the current lethal run
    prior_lethal_s: float = 0.0             # length of the lethal run that ended at the last lethal->edible flip
    expiring: bool = False
    flicker_onset: Optional[float] = None   # end of the last steady edible run when the latch was set
    steady_start: Optional[float] = None    # start of that steady edible run (latch time)
    edible_cells: frozenset = frozenset()   # cells of the last edible observation
    tainted: bool = False                   # latched period saw a merged/changed group -> onset unusable
    crowded_ts: Optional[float] = None      # last frame another fire group was within 2 cells
    crowded_lethal_ts: Optional[float] = None   # ... a LETHAL-colour group (its N phase could merge, R3)
    flips: int = 0                          # colour changes seen
    lethal_frames: int = 0                  # observed frames in the current lethal run
    # rev9 LEAD CELL (live v16.8: 48% of lethal track-frames list one moving flame on TWO adjacent cells while its
    # sprite straddles them; the planner's worst case then flips between exits frame to frame): the cell the flame is
    # entering (leading cell along its heading) and the sub-cell progress (0.5 while straddling, 0 on one cell).
    # None = no safe single cell (no current heading, not aligned, 3 cells, or another track merged in).
    lead: Optional[Cell] = None
    progress: float = 0.0
    merged_ts: Optional[float] = None       # last frame another live track vanished into this one's group


@dataclass
class Effect:
    kind: str
    onset: float
    source: str                     # "pickup" | "recolour"
    cell: Optional[Cell] = None
    ended: Optional[float] = None
    note: str = ""


def _components(cells, state) -> list:
    cells = set(cells)
    out = []
    while cells:
        s = cells.pop()
        comp, stack = {s}, [s]
        while stack:
            u = stack.pop()
            for d in _DIRS:
                n = state.neighbor(u, d)
                if n in cells:
                    cells.discard(n)
                    comp.add(n)
                    stack.append(n)
        out.append(frozenset(comp))
    return out


def _centroid(cells) -> tuple:
    xs = [c[0] for c in cells]
    ys = [c[1] for c in cells]
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def _gap(state, a: tuple, b: tuple) -> float:
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    if state.wrap:
        dx, dy = min(dx, state.width - dx), min(dy, state.height - dy)
    return dx + dy


class MazeBelief:
    """Per-frame update with the RAW observed state (once per timestamp)."""

    LEAD_CELL = True                # rev9 kill switch: FireTrack.lead / progress (single leading cell)
    LEAD_MERGE_HOLD_S = 1.0         # no lead cell for this long after another track merged into the group
    LEAD_HEADING_S = 0.6            # the heading must come from a cell change at most this old

    def __init__(self, *, max_gap: float = 0.45, flicker_gap: float = 0.60, settle_s: float = 0.60,
                 renew_s: float = 0.75, lost_s: float = 0.50):
        self.max_gap, self.flicker_gap, self.settle_s = max_gap, flicker_gap, settle_s
        self.renew_s, self.lost_s = renew_s, lost_s
        self.reset()

    def reset(self) -> None:
        self.fires: list[FireTrack] = []
        self._next = 1
        self._last_ts: Optional[float] = None
        self._last_power: dict = {}            # cell -> kind on the last frame
        self._pick_pending: dict = {}          # v16: cell -> (kind, ts) icon vanished next to the player, unconfirmed
        self._last_player: Optional[Cell] = None
        self.effects: list[Effect] = []
        self.events: deque = deque(maxlen=64)  # (ts, text) diagnostics
        self.converted: frozenset = frozenset()   # edible cells turned lethal by the last sanitize
        self.held: frozenset = frozenset()        # always empty: danger wins (REVIEW R1/R2, rev4)
        self.frame_ts: deque = deque(maxlen=160)  # observed frame timestamps (capture-gap checks)
        self._last_state_ts = None                # timestamp of the last state passed to sanitize
        self._edible_hist: deque = deque(maxlen=64)   # (ts, fids observed edible on that frame)
        self.stats = dict(frames=0, latches=0, conversions=0, pickups=0, recolours=0, reapplied=0,
                          blips_ignored=0)

    # ------------------------------------------------------------------ update
    def observe(self, state, now: Optional[float] = None) -> None:
        ts = float(getattr(state, "timestamp", 0.0) or 0.0) if now is None else float(now)
        if self._last_ts is not None and ts <= self._last_ts:
            return
        self.stats["frames"] += 1
        self.frame_ts.append(ts)
        edible = frozenset(getattr(state, "edible_enemies", None) or ()) - state.enemies
        lethal = (state.enemies - state.frozen_enemies - state.hazards) | (state.frozen_enemies - edible)
        groups = [(g, "edible") for g in _components(edible, state)] + \
                 [(g, "lethal") for g in _components(lethal, state) if len(g) <= 3]
        live = [f for f in self.fires if ts - f.last_ts <= self.max_gap]
        # greedy nearest assignment (identity across colour changes)
        pairs = []
        for gi, (g, col) in enumerate(groups):
            c = _centroid(g)
            for f in live:
                d = _gap(state, c, f.pos)
                if d <= 2.0:
                    pairs.append((d, 0 if f.colour == col else 1, gi, f.fid))
        pairs.sort()
        used_g, used_f, match = set(), set(), {}
        for d, _, gi, fid in pairs:
            if gi in used_g or fid in used_f:
                continue
            used_g.add(gi)
            used_f.add(fid)
            match[gi] = fid
        by_id = {f.fid: f for f in self.fires}
        # rev9: a track seen on the previous frame that found no group now, next to a matched group = merged into it
        # (two real flames on adjacent cells form ONE component; never collapse such a group to one cell)
        if self.LEAD_CELL and self._last_ts is not None:
            gone = [f for f in live if f.fid not in used_f and f.last_ts == self._last_ts]
            for gi, fid in match.items():
                c = _centroid(groups[gi][0])
                if any(_gap(state, c, o.pos) <= 1.5 for o in gone):
                    by_id[fid].merged_ts = ts
        for gi, (g, col) in enumerate(groups):
            c = _centroid(g)
            f = by_id.get(match.get(gi, -1))
            if f is None:
                f = FireTrack(self._next, g, c, col, ts, ts)
                self._next += 1
                if col == "edible":
                    f.edible_since = f.edible_last = ts
                else:
                    f.lethal_since, f.lethal_frames = ts, 1
                if col == "edible":
                    f.edible_cells = g
                if self.LEAD_CELL and len(g) == 1:
                    f.lead = next(iter(g))      # rev9: a new 2-cell track has no heading yet -> no lead
                self.fires.append(f)
                continue
            self._update_fire(state, f, g, c, col, ts)
        # drop lost tracks
        self.fires = [f for f in self.fires if ts - f.last_ts <= self.lost_s]
        # crowding: another fire group (any colour) within 2 cells of a track this frame (REVIEW R2/R3)
        cur = [f for f in self.fires if f.last_ts == ts]
        for f in cur:
            near = [o for o in cur if o is not f and _gap(state, o.pos, f.pos) <= 2.0]
            if near:
                f.crowded_ts = ts
            if any(o.colour == "lethal" for o in near):
                f.crowded_lethal_ts = ts
        self._edible_hist.append((ts, frozenset(f.fid for f in cur if f.colour == "edible")))
        self._effects(state, ts, edible)
        self._last_ts = ts

    def _update_fire(self, state, f: FireTrack, g, c, col: str, ts: float) -> None:
        dt = ts - f.last_ts
        dx, dy = c[0] - f.pos[0], c[1] - f.pos[1]
        if state.wrap:
            dx -= state.width * round(dx / state.width)
            dy -= state.height * round(dy / state.height)
        dist = abs(dx) + abs(dy)
        if dt > 0 and dist >= 0.25 and max(abs(dx), abs(dy)) >= 2 * min(abs(dx), abs(dy)):
            f.heading = (Direction.RIGHT if dx > 0 else Direction.LEFT) if abs(dx) >= abs(dy) else \
                (Direction.DOWN if dy > 0 else Direction.UP)
            # Positions are cell-quantised: a per-FRAME displacement (1 cell / 40 ms = 25 cells/s) is not a
            # speed. Measure cells per interval between successive cell changes; the first change after the
            # track appeared has no known start, so the speed stays unknown (0) until the second change.
            if f.move_ts is not None and ts - f.move_ts >= 0.05:
                v = min(dist / (ts - f.move_ts), 12.0)
                f.speed = v if f.speed == 0 else 0.6 * f.speed + 0.4 * v
            f.move_ts = ts
        elif dt > 0 and dist < 0.25:
            # no cell change for longer than a slow step: treat as stationary (parked blue / frozen)
            if f.speed and ts - (f.move_ts if f.move_ts is not None else f.first_ts) > 0.45:
                f.speed = 0.0
        if f.expiring and g != f.edible_cells and len(g) > len(f.edible_cells):
            f.tainted = True                 # group grew during the flicker: another fire merged in (R2)
        if col == "lethal":
            f.lethal_frames = f.lethal_frames + 1 if f.colour == "lethal" else 1
        elif f.colour == "lethal" and self._recogniser_blip(f, ts):
            # lethal -> edible after a per-fire recogniser blip: keep the edible run, no latch. The blip frames were
            # already reported lethal (enemies) when observed; nothing is made edible here.
            self.stats["blips_ignored"] += 1
            self.events.append((ts, f"fire {f.fid} lethal blip ignored ({f.lethal_frames} fr, "
                                    f"{ts - f.lethal_since:.2f} s; another fire edible throughout)"))
            f.colour, f.lethal_since = "edible", None
        if col != f.colour:
            f.flips += 1
            if col == "lethal":
                f.lethal_since = ts
            else:
                # lethal -> edible. A short lethal phase between edible runs = the end-of-effect flicker.
                if (f.edible_last is not None and f.lethal_since is not None
                        and ts - f.lethal_since <= self.flicker_gap and not f.expiring):
                    f.expiring = True
                    f.flicker_onset = f.edible_last
                    f.steady_start = f.edible_since
                    f.tainted = False
                    self.stats["latches"] += 1
                    self.events.append((ts, f"fire {f.fid} EXPIRING latch (flicker) at {sorted(g)}"))
                f.prior_lethal_s = ts - f.lethal_since if f.lethal_since is not None else 0.0
                f.edible_since = ts          # start of the current CONTINUOUS edible run
                f.lethal_since = None
        if col == "edible":
            f.edible_last = ts
            f.edible_cells = g
            if f.edible_since is None:
                f.edible_since = ts
            if f.expiring and ts - f.edible_since >= self.renew_s:
                # a continuous edible run far longer than one 180 ms flicker phase: a NEW effect renewed it
                f.expiring, f.flicker_onset = False, None
                self.events.append((ts, f"fire {f.fid} latch cleared (renewed edible)"))
        else:
            if f.lethal_since is not None and ts - f.lethal_since >= self.settle_s:
                if f.expiring:
                    self.events.append((ts, f"fire {f.fid} latch cleared (settled lethal)"))
                f.expiring, f.flicker_onset, f.edible_since, f.tainted = False, None, None, False
        f.cells, f.pos, f.colour, f.last_ts = g, c, col, ts
        if self.LEAD_CELL:
            f.lead, f.progress = self._lead_cell(state, f, g, ts)

    def _lead_cell(self, state, f: FireTrack, g, ts: float):
        """rev9: (leading cell, progress) of a 1-2 cell track with a current heading; (None, 0) when unsafe."""
        if len(g) == 1:
            return next(iter(g)), 0.0
        if (len(g) != 2 or f.heading is None or f.move_ts is None or ts - f.move_ts > self.LEAD_HEADING_S
                or (f.merged_ts is not None and ts - f.merged_ts <= self.LEAD_MERGE_HOLD_S)):
            return None, 0.0
        a, b = sorted(g)
        dx, dy = b[0] - a[0], b[1] - a[1]
        if state.wrap:
            dx -= state.width * round(dx / state.width)
            dy -= state.height * round(dy / state.height)
        hx, hy = f.heading.delta
        dot = dx * hx + dy * hy
        if abs(dx) + abs(dy) != 1 or dot == 0:
            return None, 0.0                 # not aligned with the heading (a corner straddle / a merge)
        return (b if dot > 0 else a), 0.5

    def _recogniser_blip(self, f: FireTrack, ts: float) -> bool:
        """True if ``f``'s lethal run ending at ``ts`` is a per-fire recogniser blip, not a flicker phase: short,
        within ``flicker_gap``, and another track observed edible on every captured frame from the frame ``f`` was
        last edible through the last lethal frame (a genuine phase recolours every frightened fire on the same
        frame). Already latched fires keep the unchanged logic."""
        if f.expiring or f.edible_last is None or f.lethal_since is None:
            return False
        run = ts - f.lethal_since
        if run > self.flicker_gap or (f.lethal_frames >= BLIP_MAX_FRAMES and run >= BLIP_MAX_S):
            return False
        hist = self._edible_hist
        if not hist or hist[0][0] > f.edible_last + 1e-9:
            return False                       # history does not cover the run: unknown -> unchanged logic
        others = None
        for t, fids in hist:
            if f.edible_last - 1e-9 <= t < ts - 1e-9:
                others = (fids if others is None else others & fids) - {f.fid}
                if not others:
                    return False
        return bool(others)

    def _effects(self, state, ts: float, edible) -> None:
        kinds = dict(getattr(state, "powerup_kinds", None) or ())
        power = {c: kinds.get(c, "freeze") for c in state.powerups}
        p = state.player
        # v16 (live 151614 t=108.49): an icon that vanishes next to the player may be BLINKING (last ~2 s of its
        # life), not picked: a pickup counts only once the player cell actually enters the icon cell (within
        # 0.5 s), and is cancelled when the icon shows again.
        pend = getattr(self, "_pick_pending", None)
        if pend is None:
            pend = self._pick_pending = {}
        for c, k in self._last_power.items():
            if c in power or c in pend:
                continue
            near = p is not None and _gap(state, p, c) <= 1.0 or (
                self._last_player is not None and _gap(state, self._last_player, c) <= 1.0)
            if near:
                pend[c] = (k, ts)
        for c, (k, t0) in list(pend.items()):
            if c in power or ts - t0 > 0.5:
                del pend[c]                      # blinked back / never entered: no pickup
            elif p == c or self._last_player == c:
                del pend[c]
                if k == "speed":            # a new speed pickup supersedes a running one (timer restarts)
                    for e in self.effects:
                        if e.kind == "speed" and e.ended is None:
                            e.ended = t0
                            e.note = "superseded"
                self.effects.append(Effect(k, t0, "pickup", c))
                self.stats["pickups"] += 1
                self.events.append((ts, f"pickup consumed: {k} at {c}"))
        has_edible = bool(edible)
        recent_pick = any(e.source == "pickup" and e.kind in ("freeze", "flameHunter") and e.ended is None
                          and ts - e.onset <= 1.0 for e in self.effects)
        active_edible = [e for e in self.effects if e.ended is None and e.kind in ("freeze", "flameHunter", "edible?")]
        if has_edible and not active_edible and not recent_pick:
            self.effects.append(Effect("edible?", ts, "recolour"))
            self.stats["recolours"] += 1
        if not has_edible:
            for e in active_edible:
                if ts - e.onset > 1.0 and not any(f.colour == "edible" and ts - f.last_ts < 0.3 for f in self.fires):
                    e.ended = ts
                    e.note = "no edible fire visible"
        for e in self.effects:
            if e.kind == "speed" and e.ended is None and ts - e.onset >= SPEED_EFFECT_S:
                e.ended = ts
                e.note = "measured duration"
        self.effects = self.effects[-16:]
        self._last_power = power
        self._last_player = p

    # ------------------------------------------------------------------ queries
    def fire_at(self, cell: Cell) -> Optional[FireTrack]:
        for f in self.fires:
            if cell in f.cells:
                return f
        return None

    def contact_window(self, f: FireTrack, now: float) -> tuple[float, str]:
        """(lower bound seconds of remaining edibility from ``now``, basis)."""
        if f.expiring and f.flicker_onset is not None:
            if not self._onset_reliable(f, now):
                return 0.0, "flicker-unreliable"
            return self._onset_bound(f, now), "flicker-onset"
        if f.colour != "edible":
            return 0.0, "lethal"
        near = STALENESS_S + CONTACT_MARGIN_S
        if reduce_motion() is True:
            # prefers-reduced-motion: the client draws NO flicker, so a steady blue carries no lower bound at all.
            # Only a contact this close counts as "in window" (it is still a gamble; disclosed).
            return near, "reduced-motion-unbounded"
        # "Not flickering yet" needs evidence: a steady edible run >= 2 phases (0.36 s) observed with gap-free
        # capture, unless the track was lethal before (lethal -> edible after a long lethal run = effect start).
        obs = self._obs_now(now)               # forecast states run ahead of the last captured frame
        steady = obs - (f.edible_since if f.edible_since is not None else obs)
        # Effect START evidence = a lethal run >= 0.36 s observed right before the turn to edible. A track born
        # edible, or born in a short normal phase (mid-flicker after occlusion, REVIEW B4), must first show a
        # gap-free steady edible run >= 0.36 s.
        effect_start = f.first_ts < (f.edible_since or obs) and f.prior_lethal_s >= STEADY_EVIDENCE_S - 1e-6
        crowded = f.crowded_lethal_ts is not None and obs - f.crowded_lethal_ts <= STEADY_EVIDENCE_S
        if (not effect_start and steady < STEADY_EVIDENCE_S) or crowded \
                or self._max_gap(obs - STEADY_EVIDENCE_S, obs) > GAP_FREE_S:
            return near, "unproven-steady"
        return FLICKER_TAIL_S - STALENESS_S - CONTACT_MARGIN_S, "no-flicker-yet"

    def _obs_now(self, now: float) -> float:
        return min(now, self._last_ts) if self._last_ts is not None else now

    def _max_gap(self, t0: float, t1: float) -> float:
        """Largest gap between consecutive observed frames inside [t0, t1] (t1 = an observed frame time; inf if
        the frames do not reach back to t0)."""
        ts = [t for t in self.frame_ts if t <= t1 + 1e-9]
        if not ts or ts[0] > t0 + 1e-9:
            return float("inf")
        prev, worst = None, 0.0
        for t in ts:
            if prev is not None and t > t0:
                worst = max(worst, t - prev)
            prev = t
        return worst

    def _onset_reliable(self, f: FireTrack, now: float) -> bool:
        """REVIEW R1/R2 gates for an onset-derived bound: steady run >= 0.36 s observed on the SAME track before
        the first normal phase, gap-free capture (<= GAP_FREE_S) from 0.36 s before onset to now, the track
        existed then, no merged group during the flicker and no other fire within 2 cells now."""
        onset = f.flicker_onset
        if onset is None or f.tainted:
            return False
        if f.steady_start is None or onset - f.steady_start < STEADY_EVIDENCE_S - 1e-6:
            return False
        if f.first_ts > onset - STEADY_EVIDENCE_S + 1e-6:
            return False
        if f.crowded_ts is not None and f.crowded_ts >= f.last_ts:
            return False                         # another fire within 2 cells on the track's latest frame
        return self._max_gap(onset - STEADY_EVIDENCE_S, self._obs_now(now)) <= GAP_FREE_S

    @staticmethod
    def _onset_bound(f: FireTrack, now: float) -> float:
        return max(0.0, FLICKER_TAIL_S - (now - f.flicker_onset) - STALENESS_S - CONTACT_MARGIN_S)

    # rev2 (power-up spec): effects whose end is not observable are capped at their measured duration; the
    # goldRush diamond is instant (game total x3) and has no effect state
    EFFECT_CAP_S = {"utility": 11.8, "shield": 11.8, "magnet": 6.0, "speed": 6.2, "goldRush": 0.0, "triple": 0.0}

    def active_effects(self, now: float) -> list:
        for e in self.effects:
            if e.ended is None:
                cap = self.EFFECT_CAP_S.get(e.kind)
                if cap is not None and now - e.onset >= cap:
                    e.ended = e.onset + cap
                    e.note = "duration cap"
        return [e for e in self.effects if e.ended is None]

    def sanitize(self, state, tick_s: float, lag_ticks: int = 2, now: Optional[float] = None):
        """State with edible cells the player cannot reach inside their lower bound turned LETHAL
        (moved to ``enemies``; untracked -> worst-case movers for every consumer). Steady far
        blues stay edible (their flicker warns >= 2 s ahead). Never makes anything edible: a lethal-colour
        cell is never removed from ``enemies`` and predictions are never touched (REVIEW R1/R2: danger wins).

        Re-sanitizing a state whose timestamp was already observed (``Controller.replan_current`` passes the
        stored, already-sanitized state at a new ``now``) re-applies the last conversion WITHOUT observing, so
        no phantom colour sample enters the latch logic (RELEASE QA Q1)."""
        sts = getattr(state, "timestamp", None)
        if sts is not None and sts == self._last_state_ts:
            self.stats["reapplied"] += 1
            return self.reapply(state)
        self._last_state_ts = sts
        self.observe(state, now)
        edible = frozenset(getattr(state, "edible_enemies", None) or ()) - state.enemies
        ts = float(getattr(state, "timestamp", 0.0) or 0.0) if now is None else float(now)
        latched = [f for f in self.fires if f.expiring and f.flicker_onset is not None and f.last_ts == ts
                   and f.colour == "edible"]
        self.held = frozenset()
        if not latched:
            self.converted = frozenset()
            return state
        dist = _walk(state, state.player, 40)
        bad = set()
        for f in latched:
            lo, _basis = self.contact_window(f, ts)
            cells = [c for c in f.cells if c in dist]
            d = min((dist[c] for c in cells), default=None)
            need = (d if d is not None else 99) * tick_s + lag_ticks * tick_s
            if need > lo:
                bad |= set(f.cells) & edible           # cannot reach it inside the (reliable) bound: LETHAL
        self.converted = frozenset(bad)
        if not bad:
            return state
        self.stats["conversions"] += 1
        return self.reapply(state)

    def reapply(self, state):
        """Apply the last conversion (edible -> lethal) to ``state``; never the other way."""
        edible = frozenset(getattr(state, "edible_enemies", None) or ())
        conv = edible & self.converted
        if not conv:
            return state
        try:
            return replace(state, enemies=state.enemies | conv, edible_enemies=edible - conv)
        except (TypeError, ValueError):
            return state

    def summary(self, now: float) -> str:
        n_e = sum(1 for f in self.fires if f.colour == "edible")
        n_x = sum(1 for f in self.fires if f.expiring)
        eff = ",".join(f"{e.kind}@{now - e.onset:.1f}s" for e in self.active_effects(now))
        return f"fires {len(self.fires)} edible {n_e} expiring {n_x} effects [{eff}]"


_REDUCE_MOTION: list = []


def reduce_motion() -> Optional[bool]:
    """The OS 'Reduce motion' setting (Chrome maps it to prefers-reduced-motion), read once, read-only. None =
    unknown. macOS: Accessibility > Display > Reduce motion; Windows: "Show animations in Windows"; Linux:
    unknown. See ``platform.reduce_motion``."""
    if not _REDUCE_MOTION:
        try:
            from .platform import reduce_motion as platform_reduce_motion
            _REDUCE_MOTION.append(platform_reduce_motion())
        except Exception:
            _REDUCE_MOTION.append(None)
    return _REDUCE_MOTION[0]


def _walk(state, start: Cell, limit: int) -> dict:
    """Player walking distance (walls/hazards blocked, wrap via neighbor), capped."""
    if start is None:
        return {}
    blocked = state.walls | state.hazards
    dist = {start: 0}
    fr = [start]
    k = 0
    while fr and k < limit:
        k += 1
        nx = []
        for u in fr:
            for d in _DIRS:
                v = state.neighbor(u, d)
                if v is not None and v not in blocked and v not in dist:
                    dist[v] = k
                    nx.append(v)
        fr = nx
    return dist
