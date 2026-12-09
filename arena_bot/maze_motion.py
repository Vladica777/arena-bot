"""Observed-motion flame tracking for the Maze bot (pixels only).

Why
---
The planner and ``MazeInputTiming.forecast`` treat every moving enemy as a
worst-case mover: from its current cell it may step in ANY direction, so the
cell right behind a flame that is visibly running away is as dangerous as the
cell in front of it. That can falsely box the player in. This module relaxes
the "may reverse on any tick" assumption, but only for a flame whose heading
has been positively verified from consecutive recognised frames.

Observed-motion assumption (a heuristic, not a game rule)
--------------------------------------------------------
The recorded IQOS producer saw no flame reversal in ~1240 clearly tracked
frame pairs. We assume a verified flame keeps not reversing for the next
tick: its next cells are ALL legal neighbours of its cell(s) except straight
behind (forward AND both side exits; a flame can turn at a junction, so this
never collapses to straight-only). For a two-cell group the rear cell's side
exits are included too, because two flames in convoy look the same as one
tweening sprite on the grid. Nothing here claims a
flame can never reverse: from tick 2 on the planner/forecast spread the
predicted cells in every direction again, contact with the flame's own cells
stays blocked, and every frame re-verifies from scratch.

Tracking (``MotionTracker``)
----------------------------
Wraps any recogniser with ``observe(frame, timestamp=...) -> MazeObservation``
(``MazeVision``, ``IQOSMazeTracker`` ...) and only reads the returned grid
state (no sprites, no game internals, no inputs, no network/DOM).

* Enemy cells (``enemies | frozen_enemies | hazards``) are split into
  4-connected components (wrap-aware only when ``state.wrap``). A component of
  one cell, or two adjacent cells (a sprite tweening between cells), is a flame
  candidate; bigger groups, groups touching a frozen/hazard cell or a wall are
  never tracked.
* A candidate continues a track from the previous frame only if the match is
  mutually unique: exactly one previous component within ``match_radius`` of
  it and exactly one current component within ``match_radius`` of that one.
  The centroid step must be purely cardinal and at most one cell (0.5 for a
  single<->pair tween). Anything else starts a fresh, unverified track.
* A heading is VERIFIED after ``min_transitions`` (default 2) consecutive
  non-zero steps in the same direction. A turn or reversal restarts the
  count at 1. Frames where the grid position did not change (the sprite
  tweens inside a cell) keep the verified heading for ``hold_s`` after the last
  step, then it lapses.
* A verified flame is marked tracked only when: no other enemy cell (moving,
  frozen or hazard) is within ``isolation`` WALKING cells (forced-reversal
  risk), a two-cell group lies along the heading, and its leading cell has at
  least one legal non-reverse exit (dead end => full reach).

Reset rules: all tracks are dropped on ``reset()``, on an invalid observation
(``state is None``), when the grid size or wrap changes, when
>= ``layout_change_cells`` wall cells change, and when consecutive recognised
frames are more than ``max_gap`` s apart or time does not advance.

Output (``MotionMazeState``)
----------------------------
The wrapped state re-emitted as a ``MotionMazeState``: ``enemy_predictions``
= original predictions (e.g. IQOS's own, kept verbatim and never attributed
to a source) UNION the next cells of our tracked flames; ``tracked_enemies``
= the cells of those flames; ``motion_tracks`` = per-flame evidence (cells,
lead, heading, next cells). Untracked/unknown flames stay full worst-case
movers. Enemies stay contact-blocked; frozen enemies stay contact-blocked but
may be adjacent (unchanged semantics).

``threat_seeds(state)`` is the single source of planner flood seeds: untracked
moving enemies at distance 0, predictions at 1; a source is omitted from the
distance-0 seeds only if ``verified_tracks`` re-validates its track against the
state (all cells in ``tracked_enemies`` and moving, not frozen/hazard, next
cells equal to the recomputed legal non-reverse exits, non-empty and present
in ``enemy_predictions``). Missing/inconsistent metadata => conservative.

Known limits: grid positions only (sprite tween offsets are not used), so
two flames overlapping in ONE cell are indistinguishable from one flame; a
flame that reverses right after verification (unobserved in the recordings,
or a game rule we have not seen) is only covered from tick 2; ``hold_s`` lets
a paused flame keep its heading briefly; isolation is walking distance (v7;
was Manhattan, which let wall-separated flames cancel tracking). Edible
(blue) flames from the optional ``edible_enemies`` field are never danger here
(see ``without_edible``); maze
distance. Predictions are a heuristic, never a guarantee.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
import math
from typing import Any, Iterable, Optional

from .maze import MazeObservation, MazeState
from .model import Cell, Direction

__all__ = ["MotionTrack", "MotionMazeState", "MotionTracker", "legal_exits", "next_cells",
           "verified_tracks", "tracked_sources", "threat_seeds", "threat_distances", "track_reach", "pocket_cells", "continuation_survives", "exit_timing_ok",
           "edible_cells", "without_edible",
           "walk_distances"]

_DIRS = (Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT)
_EPS = 1e-6


@dataclass(frozen=True)
class MotionTrack:
    """Evidence for one tracked flame (all cells relative to the observed frame)."""
    cells: frozenset[Cell]       # enemy cells of this flame (1, or 2 while tweening)
    lead: Cell                   # cell it is moving out of / into (front cell of a pair)
    heading: Direction           # verified heading
    next_cells: frozenset[Cell]  # non-reverse legal exits of every cell (see ``next_cells``)


@dataclass(frozen=True)
class MotionMazeState(MazeState):
    """MazeState plus observed-motion metadata (empty defaults = conservative)."""
    tracked_enemies: frozenset[Cell] = field(default_factory=frozenset)
    motion_tracks: tuple[MotionTrack, ...] = ()


# ----------------------------------------------------------------- geometry

def legal_exits(state: MazeState, lead: Cell, heading: Direction,
                own: Iterable[Cell] = ()) -> frozenset[Cell]:
    """Passable neighbours of ``lead`` except straight behind (and the flame's own cells)."""
    own = frozenset(own)
    out = set()
    for d in _DIRS:
        if d is heading.opposite:
            continue
        n = state.neighbor(lead, d)
        if state.passable(n) and n not in own and n != lead:
            out.add(n)
    return frozenset(out)  # type: ignore[arg-type]


def next_cells(state: MazeState, cells: Iterable[Cell], heading: Direction) -> frozenset[Cell]:
    """Non-reverse exits of EVERY cell of a flame group (a two-cell group may
    be two flames in convoy rather than one tweening sprite, so the rear cell's
    side exits are included too)."""
    own = frozenset(cells)
    out: set[Cell] = set()
    for c in own:
        out |= legal_exits(state, c, heading, own)
    return frozenset(out)


def _delta(a: float, b: float, size: int, wrap: bool) -> float:
    d = b - a
    if wrap and size:
        d -= size * round(d / size)
    return d


def _manhattan(state: MazeState, a: Cell, b: Cell) -> int:
    dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
    if state.wrap:
        dx, dy = min(dx, state.width - dx), min(dy, state.height - dy)
    return dx + dy


def _centroid(state: MazeState, cells: frozenset[Cell]) -> tuple[float, float]:
    pts = sorted(cells)
    x0, y0 = pts[0]
    sx = sum(_delta(x0, x, state.width, state.wrap) for x, _ in pts) / len(pts)
    sy = sum(_delta(y0, y, state.height, state.wrap) for _, y in pts) / len(pts)
    return x0 + sx, y0 + sy


def _components(state: MazeState, cells: frozenset[Cell]) -> list[frozenset[Cell]]:
    todo = set(cells)
    out = []
    for seed in sorted(cells):
        if seed not in todo:
            continue
        todo.discard(seed)
        comp, stack = {seed}, [seed]
        while stack:
            cur = stack.pop()
            for d in _DIRS:
                n = state.neighbor(cur, d)
                if n is not None and n in todo:
                    todo.discard(n)
                    comp.add(n)
                    stack.append(n)
        out.append(frozenset(comp))
    return out


def _lead_of(state: MazeState, cells: frozenset[Cell], heading: Direction) -> Optional[Cell]:
    """Single cell: itself. Adjacent pair along the heading: the front cell."""
    if len(cells) == 1:
        return next(iter(cells))
    if len(cells) == 2:
        a, b = sorted(cells)
        if state.neighbor(a, heading) == b:
            return b
        if state.neighbor(b, heading) == a:
            return a
    return None


# ----------------------------------------------------------------- edible (v7)

def edible_cells(state: MazeState) -> frozenset[Cell]:
    """Positively identified edible (blue) flame cells of THIS frame.

    Optional ``edible_enemies`` field published by the recogniser/strategy
absent => empty. No
    effect duration is assumed: the next frame without the cell makes it a
    normal flame again.

    DANGER WINS (review R-1, corridors contract rev 1): a cell that is ALSO
    listed in ``enemies``, ``frozen_enemies`` or ``hazards`` is not edible;
    only blue-only cells (the tracker's normal, disjoint output) are."""
    e = frozenset(getattr(state, "edible_enemies", None) or ())
    if not e:
        return e
    return e - state.enemies - state.frozen_enemies - state.hazards


def without_edible(state: MazeState) -> MazeState:
    """``state`` with edible flame cells removed from every danger set.

    Since danger wins (see ``edible_cells``) an edible cell is never in a
    danger set, so this is the identity for every producer; it is kept as
    the single execution entry point (and still drops stale motion tracks
    that overlap an edible-only cell). ``edible_enemies`` is kept verbatim
    for the planner, which applies the same danger-wins rule."""
    e = edible_cells(state)
    if not e or not (e & (state.enemies | state.frozen_enemies)):
        return state
    extra = {}
    if hasattr(state, "tracked_enemies"):
        keep = tuple(t for t in getattr(state, "motion_tracks", ()) if not (t.cells & e))
        extra = dict(tracked_enemies=state.tracked_enemies - e, motion_tracks=keep)
    return replace(state, enemies=state.enemies - e, frozen_enemies=state.frozen_enemies - e, **extra)


def walk_distances(state: MazeState, sources: Iterable[Cell], limit: int) -> dict[Cell, int]:
    """Walking distance (open cells, wrap-aware via ``neighbor``) up to ``limit``."""
    dist: dict[Cell, int] = {}
    frontier = []
    for c in sources:
        if c not in dist:
            dist[c] = 0
            frontier.append(c)
    d = 0
    while frontier and d < limit:
        d += 1
        nxt = []
        for c in frontier:
            for k in _DIRS:
                n = state.neighbor(c, k)
                if n is None or n in dist or n in state.walls:
                    continue
                dist[n] = d
                nxt.append(n)
        frontier = nxt
    return dist


# ----------------------------------------------------------------- seeds

def verified_tracks(state: MazeState) -> tuple[MotionTrack, ...]:
    """Tracks of ``state`` that are consistent with the state itself.

    A track counts only if all its cells are in ``tracked_enemies`` and in
    ``enemies - frozen_enemies - hazards`` (none on a wall), its lead/heading
    are structurally valid, and its next cells equal the recomputed legal
    non-reverse exits, are non-empty and are all in ``enemy_predictions``.
    Plain ``MazeState`` (no metadata) => no tracks.
    """
    tracked = getattr(state, "tracked_enemies", None) or frozenset()
    tracks = getattr(state, "motion_tracks", None) or ()
    if not tracked or not tracks:
        return ()
    moving = state.enemies - state.frozen_enemies - state.hazards - edible_cells(state)
    preds = state.enemy_predictions
    out = []
    for t in tracks:
        cells = getattr(t, "cells", None)
        if not cells or not cells <= tracked or not cells <= moving or cells & state.walls:
            continue
        if not isinstance(t.heading, Direction) or _lead_of(state, cells, t.heading) != t.lead:
            continue
        expected = next_cells(state, cells, t.heading)
        if (not expected or t.next_cells != expected or not expected <= preds
                or not legal_exits(state, t.lead, t.heading, cells)):
            continue
        out.append(t)
    return tuple(out)


def tracked_sources(state: MazeState) -> frozenset[Cell]:
    """Enemy cells whose verified non-reverse next steps are in ``enemy_predictions``."""
    out: set[Cell] = set()
    for t in verified_tracks(state):
        out |= t.cells
    return frozenset(out)


def threat_distances(state: MazeState, limit: int) -> dict[Cell, int]:
    """Earliest tick (<= ``limit``) at which a DANGEROUS flame may occupy each cell.

    Heading-aware for verified tracks (v7 QA fix F1): a verified flame keeps its
    no-reversal property on EVERY later tick, not just the first; it may turn at
    junctions (any non-reverse exit) and reverses only where no other exit exists
    (dead end). This is the same observed-motion assumption the predictions
    already use (no reversal in ~1240 tracked frame pairs), applied over the
    flood instead of being dropped after tick 1. Everything else stays worst
    case: untracked moving enemies and hazards spread in all directions from
    tick 0, and predictions that are not a verified track's own next cells
    (e.g. supplied by the recogniser) spread in all directions from tick 1.
    Distances are walking distances (walls are cells; wrap via ``neighbor``).
    Contact cells (the flames' own cells) are at 0. Plain MazeState => exactly
    the BFS of ``threat_seeds``.
    """
    tracks = verified_tracks(state)
    own_next: set[Cell] = set()
    for t in tracks:
        own_next |= t.next_cells
    seeds = {c: 0 for c in state.enemies - state.frozen_enemies - edible_cells(state)
             if c not in tracked_sources(state)}
    for c in state.enemy_predictions - own_next:
        seeds.setdefault(c, 1)
    # Omnidirectional BFS for untracked sources (seeds at 0 or 1, layered).
    dist: dict[Cell, int] = {}
    frontier = sorted(c for c, v in seeds.items() if v == 0)
    late = sorted(c for c, v in seeds.items() if v == 1)
    for c in frontier:
        dist[c] = 0
    d = 0
    while (frontier or late) and d < limit:
        d += 1
        nxt = []
        for c in frontier:
            for k in _DIRS:
                n = state.neighbor(c, k)
                if n is not None and n not in state.walls and n not in dist:
                    dist[n] = d
                    nxt.append(n)
        if d == 1:
            for c in late:
                if c not in dist:
                    dist[c] = 1
                    nxt.append(c)
            late = []
        frontier = nxt
    for c, v in track_reach(state, tracks, limit).items():
        if v < dist.get(c, 10 ** 9):
            dist[c] = v
    return dist


_POCKET_CACHE: dict = {}


def pocket_cells(state: MazeState) -> frozenset[Cell]:
    """Open cells of dead-end pockets: removed by repeated leaf peeling
    (degree <= 1 among open cells, wrap via ``neighbor``). A pocket's only way
    out is back through its mouth. Cached per (size, wrap, walls)."""
    key = (state.width, state.height, state.wrap, state.walls)
    hit = _POCKET_CACHE.get(key)
    if hit is not None:
        return hit
    open_ = {(x, y) for y in range(state.height) for x in range(state.width) if (x, y) not in state.walls}
    nb = {c: {n for d in _DIRS if (n := state.neighbor(c, d)) is not None and n in open_ and n != c}
          for c in open_}
    deg = {c: len(v) for c, v in nb.items()}
    stack = [c for c, k in deg.items() if k <= 1]
    peeled: set[Cell] = set()
    while stack:
        c = stack.pop()
        if c in peeled:
            continue
        peeled.add(c)
        for n in nb[c]:
            if n not in peeled:
                deg[n] -= 1
                if deg[n] <= 1:
                    stack.append(n)
    out = frozenset(peeled) if len(peeled) < len(open_) else frozenset()   # a tree map: no pockets
    if len(_POCKET_CACHE) > 16:
        _POCKET_CACHE.clear()
    _POCKET_CACHE[key] = out
    return out


def exit_timing_ok(state: MazeState, start: Cell, heading: Direction, commit: int, slack: int,
                   dist: Optional[dict] = None) -> bool:
    """Planner exit-timing rule for KEEPING the heading (v7 review R-5).

    Mirrors ``maze.py`` ``exit_status``/``corridor_ok`` (maze-corridors-v7
    contract; ``slack`` = the planner's ``exit_slack``). The player on
    ``start`` keeps ``heading`` for ``commit`` steps (stops at a wall):

    * False if a step ENTERS a dead-end pocket from outside (stricter than the
      planner, which allows a pocket whose exit stays open: a reflex hold never
      goes into one), or a step's cell is frozen/hazard or may hold a flame
      when reached (``threat_distances`` <= tick).
    * Inside a pocket already: False if a flame may reach the pocket's exit
      e first (threat(e) <= tau + depth + slack, the planner's hard refusal);
      otherwise judged from e.
    * Corridor (core cell of degree 2): False only for a PINCER -- both ends
      y closed (threat(y) <= tau + d(y) + slack, or every onward corridor of
      an open end closed: two-level pincer) by DIFFERENT danger groups. A
      single flame head-on/behind is the race's job (``continuation_survives``,
      which the controller requires in addition).
    * Junction: False if every corridor out of it is closed by >= 2 groups.
    * Pure cycle / open area: True.
    """
    pockets = pocket_cells(state)
    if dist is None:
        dist = threat_distances(state, 4 * (state.width + state.height) + commit + slack)
    inf = 10 ** 9
    static = state.frozen_enemies | state.hazards

    cur, tau = start, 0
    for _ in range(commit):
        tau += 1
        nxt = state.neighbor(cur, heading)
        if state.passable(nxt) and nxt != cur:
            if nxt in pockets and cur not in pockets:
                return False
            cur = nxt  # type: ignore[assignment]
        if cur in static or dist.get(cur, inf) <= tau:
            return False
    if not dist:
        return True

    def open_nb(c: Cell) -> list:
        return [n for n in (state.neighbor(c, k) for k in _DIRS) if state.passable(n) and n != c]

    def core_nb(c: Cell) -> list:
        return [n for n in open_nb(c) if n not in pockets]

    if cur in pockets:
        seen, front, depth, exit_cell = {cur}, [cur], 0, None
        while front and exit_cell is None:
            depth += 1
            nxt_front = []
            for c in front:
                for n in open_nb(c):
                    if n in seen:
                        continue
                    seen.add(n)
                    if n not in pockets:
                        exit_cell = n
                        break
                    nxt_front.append(n)
                if exit_cell is not None:
                    break
            front = nxt_front
        if exit_cell is None:
            return True                     # a tree map: no core, no exit rule
        if dist.get(exit_cell, inf) <= tau + depth + slack:
            return False
        cur, tau = exit_cell, tau + depth

    # danger groups (which flame closes what), worst-case walking distances
    danger = (state.enemies - edible_cells(state)) | state.hazards | state.enemy_predictions
    span = 4 * (state.width + state.height)
    groups = [walk_distances(state, comp, span) for comp in _components(state, frozenset(danger))]

    def closing(y: Cell, deadline: int) -> frozenset:
        hit = frozenset(i for i, g in enumerate(groups) if g.get(y, inf) <= deadline)
        if hit or not groups:
            return hit or frozenset({-1})
        return frozenset({min(range(len(groups)), key=lambda i: groups[i].get(y, inf))})

    def chain(c: Cell):
        """((end, d), (end, d)) for a degree-2 core cell, None for a pure cycle."""
        ends = []
        for first in core_nb(c):
            back, x, d = c, first, 1
            while len(core_nb(x)) == 2 and x != c:
                back, x = x, next(n for n in core_nb(x) if n != back)
                d += 1
            if x == c:
                return None
            ends.append((x, d))
        return tuple(ends)

    def beyond(y: Cell, t: int, own: frozenset):
        shut: frozenset = frozenset()
        for n in core_nb(y):
            if dist.get(n, inf) <= 0:
                continue
            if len(core_nb(n)) >= 3:
                far, d = n, 1
            else:
                ends2 = chain(n)
                if ends2 is None:
                    return None
                if frozenset(z for z, _ in ends2) == own:
                    continue
                others = [(z, dz) for z, dz in ends2 if z != y]
                if not others:
                    return None
                far, dz = min(others, key=lambda e: e[1])
                d = 1 + dz
            deadline = t + d + slack
            if dist.get(far, inf) > deadline:
                return None
            shut |= closing(far, deadline)
        return shut or None

    deg = len(core_nb(cur))
    if deg == 2:
        ends = chain(cur)
        if ends is None or len(ends) != 2:
            return True                     # pure cycle
        own = frozenset(y for y, _ in ends)
        closers = []
        for y, dy in ends:
            deadline = tau + dy + slack
            if dist.get(y, inf) > deadline:
                onward = beyond(y, tau + dy, own)
                if onward is None:
                    return True
                closers.append(onward)
            else:
                closers.append(closing(y, deadline))
        return len(closers[0] | closers[1]) <= 1 and closers[0] == closers[1]
    if deg >= 3:
        shut = beyond(cur, tau, frozenset())
        return shut is None or len(shut) <= 1
    return True


def continuation_survives(state: MazeState, start: Cell, heading: Direction, t0: int, commit: int,
                          horizon: int, dist: Optional[dict] = None, reversals: int = 0) -> bool:
    """True if the player can keep going WITHOUT reversing and stay ahead of
    every dangerous flame for ``horizon`` ticks (v7 review R-3 / R-5).

    Physical model: at tick ``t0`` the player is on ``start`` moving along
    ``heading``; it first runs straight ``commit`` steps (keys already in
    flight / input delay; it stops at a wall), then may turn at any cell but
    never reverse (a reversal needs another delayed key -- the option being
    compared against) and never ENTERS a dead-end pocket from outside one
    (``pocket_cells``: the only exit is back through the flames' side). A
    cell x reached at tick t is safe only if ``threat_distances`` > t
    (flames at one cell per tick, heading-aware for verified tracks,
    omnidirectional worst case otherwise -- conservative for slower flames)
    and it is not a frozen-flame / hazard cell. Dead ends end a branch.
    ``dist`` may be passed to reuse one ``threat_distances`` call.

    ``reversals`` (default 0) allows that many reversals AFTER the straight
    commitment (the earliest a key decided now could act). Used by the food
    damper: holding only postpones the planner's reversal by one decision, so
    "keep going, and reverse later if needed" must survive -- still over the
    full horizon, never just the next cells. R-3 flee holds use 0."""
    if dist is None:
        dist = threat_distances(state, t0 + commit + horizon + 2)
    inf = 10 ** 9
    static = state.frozen_enemies | state.hazards
    pockets = pocket_cells(state)
    in_pocket = start in pockets

    # v8: a start INSIDE a pocket survives only along a branch that gets OUT
    # of the pocket (back through its entrance) safely: running deeper, or
    # waiting at a leaf, merely postpones being trapped (reproduced:
    # corridor_stress seed 1 @310 ms, the R-3 flee hold kept the player running
    # into a 17-cell dead-end region "for 8 safe ticks" and it was caught).
    # Pocket cells may be used until the branch is out; never re-entered after.
    # The horizon is stretched so a deep pocket's exit can be reached.

    def ok(c: Cell, t: int, out: bool) -> bool:
        if c in static or dist.get(c, inf) <= t:
            return False
        if c in pockets and c != start:
            return in_pocket and not out
        return True

    cur, t = start, t0
    out = not in_pocket
    if not ok(cur, t, out):
        return False
    for _ in range(commit):
        t += 1
        nxt = state.neighbor(cur, heading)
        if state.passable(nxt):
            cur = nxt  # type: ignore[assignment]
        if not ok(cur, t, out):
            return False
        out = out or cur not in pockets
    # Branch state: (cell, heading, reversals used, tick it got out or None).
    # Out-of-pocket start: out from t0 and must survive to t0 + commit + horizon
    # (unchanged v7 rule). In-pocket start: a branch succeeds once it has been
    # out for ``horizon`` ticks; the search may run up to the pocket size longer.
    te0 = t if out else None
    front = {(cur, heading, 0, te0)}
    end = t0 + commit + horizon + (min(len(pockets), 40) if in_pocket else 0)
    if in_pocket:
        dist = threat_distances(state, end + 2)
    while t < end:
        t += 1
        nxt_front = set()
        for c, h, r, te in front:
            moved = False
            for k in _DIRS:
                rr = r + (k is h.opposite)
                if rr > reversals:
                    continue
                n = state.neighbor(c, k)
                if not state.passable(n):
                    continue
                if k is not h.opposite:
                    moved = True
                if ok(n, t, te is not None):        # type: ignore[arg-type]
                    nxt_front.add((n, k, rr, te if te is not None or n in pockets else t))
            if not moved and ok(c, t, te is not None):
                nxt_front.add((c, h, r, te))   # stopped at a dead end: waits (still must stay safe)
        if not nxt_front:
            return False
        front = nxt_front
        if in_pocket and any(te is not None and t - te >= horizon for *_, te in front):
            return True
    return not in_pocket


def track_reach(state: MazeState, tracks: Iterable[MotionTrack], limit: int) -> dict[Cell, int]:
    """Heading-aware earliest tick (<= ``limit``) each cell may hold one of the
    verified ``tracks``: BFS over (cell, heading), any exit except straight back,
    reversal only at a dead end. Track cells are at 0, their legal next cells at 1."""
    dist: dict[Cell, int] = {}
    for t in tracks:
        for c in t.cells:
            dist[c] = 0
        seen = {(c, t.heading) for c in t.cells}
        front = [(c, t.heading) for c in t.cells]
        tick = 0
        while front and tick < limit:
            tick += 1
            nxt = []
            for c, h in front:
                exits = []
                for k in _DIRS:
                    if k is h.opposite:
                        continue
                    n = state.neighbor(c, k)
                    if n is not None and n not in state.walls:
                        exits.append((n, k))
                if not exits:                      # dead end: it must reverse
                    n = state.neighbor(c, h.opposite)
                    if n is not None and n not in state.walls:
                        exits.append((n, h.opposite))
                for n, k in exits:
                    if (n, k) in seen:
                        continue
                    seen.add((n, k))
                    if dist.get(n, 10 ** 9) > tick:
                        dist[n] = tick
                    nxt.append((n, k))
            front = nxt
    return dist


def threat_seeds(state: MazeState) -> dict[Cell, int]:
    """Flood seeds for the planner's moving-threat distances.

    Untracked moving enemies (``enemies - frozen_enemies``, hazards included)
    at 0, ``enemy_predictions`` at 1 (a cell that is both stays 0). Sources of
    verified tracks are omitted from the 0 seeds; they remain contact cells
    (callers keep ``enemies`` blocked). On a plain ``MazeState`` this equals
    the original seeding."""
    skip = tracked_sources(state) | edible_cells(state)
    seeds = {c: 0 for c in state.enemies - state.frozen_enemies if c not in skip}
    for c in state.enemy_predictions:
        seeds.setdefault(c, 1)
    return seeds


# ----------------------------------------------------------------- tracker

@dataclass
class _Track:
    cells: frozenset[Cell]
    pos: tuple[float, float]
    trackable: bool
    heading: Optional[Direction] = None
    streak: int = 0
    moved_ts: Optional[float] = None


class MotionTracker:
    """Wraps a Maze recogniser and adds cautious observed-motion tracks.

    ``observe(frame, timestamp=None)`` returns the wrapped observation with its
    state re-emitted as ``MotionMazeState`` (or unchanged when ``state`` is
    None). Every other attribute is delegated to the wrapped recogniser.
    See the module docstring for the tracking and reset rules.
    """

    def __init__(self, wrapped: Any, *, max_gap: float = 0.3, hold_s: float = 0.35,
                 min_transitions: int = 2, match_radius: float = 2.0, isolation: int = 3,
                 layout_change_cells: int = 3):
        if min_transitions < 1:
            raise ValueError("min_transitions must be >= 1")
        if max_gap <= 0 or hold_s < 0 or match_radius < 1.0 or isolation < 0:
            raise ValueError("bad MotionTracker parameters")
        self._wrapped = wrapped
        self.max_gap = float(max_gap)
        self.hold_s = float(hold_s)
        self.min_transitions = int(min_transitions)
        self.match_radius = float(match_radius)
        self.isolation = int(isolation)
        self.layout_change_cells = int(layout_change_cells)
        self.motion_resets = 0
        self._clear("init")
        self.motion_resets = 0

    # -- delegation
    def __getattr__(self, name: str) -> Any:
        # Only called for attributes not found on the wrapper itself.
        wrapped = self.__dict__.get("_wrapped")
        if wrapped is None:
            raise AttributeError(name)
        return getattr(wrapped, name)

    @property
    def wrapped(self) -> Any:
        return self._wrapped

    # -- state
    def _clear(self, why: str) -> None:
        self._tracks: list[_Track] = []
        self._last_state: Optional[MazeState] = None
        self._last_ts: Optional[float] = None
        self.last_tracks: tuple[MotionTrack, ...] = ()
        self.last_motion_reason = why
        self.motion_resets += 1

    def reset(self) -> None:
        """Forget all tracks and reset the wrapped recogniser (if it can)."""
        self._clear("reset")
        inner = getattr(self._wrapped, "reset", None)
        if callable(inner):
            inner()

    # -- main entry
    def observe(self, frame: Any, timestamp: Optional[float] = None) -> MazeObservation:
        obs = self._wrapped.observe(frame, timestamp=timestamp)
        state = getattr(obs, "state", None)
        if not isinstance(state, MazeState):
            self._clear(f"invalid observation: {getattr(obs, 'reason', '')}")
            return obs
        ts = float(state.timestamp)
        prev = self._last_state
        if prev is not None:
            why = None
            if (prev.width, prev.height, prev.wrap) != (state.width, state.height, state.wrap):
                why = "grid changed"
            elif len(prev.walls ^ state.walls) >= self.layout_change_cells:
                why = "layout changed"
            elif self._last_ts is None or not 0 < ts - self._last_ts <= self.max_gap:
                why = "frame gap"
            if why is not None:
                self._clear(why)
        self._tracks = self._update(state, ts)
        self._last_state, self._last_ts = state, ts
        tracks = self._qualify(state, ts)
        self.last_tracks = tracks
        tracked: set[Cell] = set()
        preds = set(state.enemy_predictions)
        for t in tracks:
            tracked |= t.cells
            preds |= t.next_cells
        values = {f.name: getattr(state, f.name) for f in fields(state) if f.init}
        values.update(enemy_predictions=frozenset(preds), tracked_enemies=frozenset(tracked),
                      motion_tracks=tracks)
        return MazeObservation(MotionMazeState(**values), obs.reason)

    def _update(self, state: MazeState, ts: float) -> list[_Track]:
        danger = (state.enemies | state.frozen_enemies | state.hazards) - edible_cells(state)
        static = state.frozen_enemies | state.hazards
        comps = _components(state, danger)
        cur = []
        for comp in comps:
            ok = len(comp) <= 2 and not comp & static and not comp & state.walls
            cur.append(_Track(comp, _centroid(state, comp), ok))
        prev = self._tracks
        r2 = self.match_radius + _EPS

        def dist(a: _Track, b: _Track) -> float:
            dx = _delta(a.pos[0], b.pos[0], state.width, state.wrap)
            dy = _delta(a.pos[1], b.pos[1], state.height, state.wrap)
            return math.hypot(dx, dy)

        for c in cur:
            if not c.trackable:
                continue
            near = [p for p in prev if dist(p, c) <= r2]
            if len(near) != 1 or not near[0].trackable:
                continue
            p = near[0]
            if sum(1 for o in cur if dist(p, o) <= r2) != 1:
                continue                      # another current group could be the same flame
            dx = _delta(p.pos[0], c.pos[0], state.width, state.wrap)
            dy = _delta(p.pos[1], c.pos[1], state.height, state.wrap)
            if abs(dx) < _EPS and abs(dy) < _EPS:
                if p.heading is not None and p.moved_ts is not None and ts - p.moved_ts <= self.hold_s:
                    c.heading, c.streak, c.moved_ts = p.heading, p.streak, p.moved_ts
                continue
            if (abs(dx) > _EPS and abs(dy) > _EPS) or max(abs(dx), abs(dy)) > 1.0 + _EPS:
                continue                      # diagonal or too far: start over
            if abs(dx) > _EPS:
                d = Direction.RIGHT if dx > 0 else Direction.LEFT
            else:
                d = Direction.DOWN if dy > 0 else Direction.UP
            if not self._step_consistent(state, p.cells, c.cells, d):
                continue
            c.heading = d
            if p.heading is d:
                c.streak = p.streak + 1
            elif (p.heading is not None and d is not p.heading.opposite
                  and p.streak >= self.min_transitions
                  and c.cells - p.cells <= next_cells(state, p.cells, p.heading)):
                # v7 QA F1: a verified flame turning into one of its own predicted
                # non-reverse exits (a corner/junction) is still the verified
                # motion; restarting verification here made every corner turn an
                # omnidirectional threat for two ticks (tailgate@330 flight).
                c.streak = p.streak + 1
            else:
                c.streak = 1
            c.moved_ts = ts
        return cur

    @staticmethod
    def _step_consistent(state: MazeState, before: frozenset[Cell], after: frozenset[Cell],
                         d: Direction) -> bool:
        """Every new cell overlaps or is one legal step (``d``) from an old cell."""
        for c in after:
            if c in before:
                continue
            back = state.neighbor(c, d.opposite)
            if back is None or back not in before or not state.passable(c):
                return False
        return True

    def _qualify(self, state: MazeState, ts: float) -> tuple[MotionTrack, ...]:
        danger = (state.enemies | state.frozen_enemies | state.hazards) - edible_cells(state)
        out = []
        for t in self._tracks:
            if not t.trackable or t.heading is None or t.streak < self.min_transitions:
                continue
            if t.moved_ts is None or ts - t.moved_ts > self.hold_s:
                continue
            if not t.cells <= state.enemies:
                continue
            others = danger - t.cells
            # Isolation by WALKING distance: a flame behind a wall with a long
            # path around it cannot force this one to reverse (v7 user steering).
            near = walk_distances(state, t.cells, self.isolation)
            if any(c in near for c in others):
                continue
            lead = _lead_of(state, t.cells, t.heading)
            if lead is None:
                continue
            if not legal_exits(state, lead, t.heading, t.cells):
                continue                      # dead end: it must reverse, keep full reach
            out.append(MotionTrack(t.cells, lead, t.heading, next_cells(state, t.cells, t.heading)))
        out.sort(key=lambda m: sorted(m.cells))
        return tuple(out)
