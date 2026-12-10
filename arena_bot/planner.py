"""Grid Snake move planner (stdlib only).

Entry point: ``choose_move(state) -> Plan``.

Movement model (shared with the simulator helpers below):

* ``state.snake`` is head first. Each tick the head moves one cell.
* If the new head cell holds food, ``growth`` segments are queued. While
  growth is pending the tail stays put (one pending unit consumed per tick);
  otherwise the tail cell is vacated in the same tick, so the head may
  legally move into the current tail cell.
* Walls (bounded grids), obstacles and occupied body cells are fatal.
  Reversing (opposite of ``state.direction`` or into the neck) is forbidden.

Strategy:

1. For every legal first move, a time-aware BFS finds the shortest path to
   each reachable food (up to ``max_food_candidates``). "Time-aware" means a
   body cell of segment ``i`` counts as free from tick ``len - i + pending``
   on, so paths may run through cells the tail will have vacated.
2. Candidates (shortest first) are replayed with the exact simulator; the
   resulting post-meal snake must still be able to reach its own trailing
   body (tail-chase cycle), otherwise the food is treated as a trap.
3. Without a safe food path: pick a legal move whose result keeps the tail
   reachable, maximising reachable area; if none is safe, maximise area.

Work per call is bounded: at most 4 food BFS passes, 4*max_food_candidates
replay+escape checks (cut short by ``time_budget``) and 4 fallback passes,
each O(width*height).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import time
from typing import Iterator, Optional

from .model import Cell, Direction, GameState, Plan

__all__ = ["choose_move", "legal_moves", "validate_state", "advance"]

DIRECTIONS: tuple[Direction, ...] = (Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT)

Body = tuple[Cell, ...]


@dataclass(frozen=True)
class _Grid:
    width: int
    height: int
    wrap: bool
    obstacles: frozenset

    def in_bounds(self, cell: Cell) -> bool:
        return 0 <= cell[0] < self.width and 0 <= cell[1] < self.height

    def step(self, cell: Cell, direction: Direction) -> Optional[Cell]:
        dx, dy = direction.delta
        x, y = cell[0] + dx, cell[1] + dy
        if self.wrap:
            return x % self.width, y % self.height
        if 0 <= x < self.width and 0 <= y < self.height:
            return x, y
        return None

    def open_neighbors(self, cell: Cell) -> Iterator[Cell]:
        for d in DIRECTIONS:
            n = self.step(cell, d)
            if n is not None and n not in self.obstacles:
                yield n

    def direction_between(self, a: Cell, b: Cell) -> Optional[Direction]:
        for d in DIRECTIONS:
            if self.step(a, d) == b:
                return d
        return None


def _grid_of(state: GameState) -> _Grid:
    w, h = state.width, state.height
    obstacles = frozenset(c for c in state.obstacles if 0 <= c[0] < w and 0 <= c[1] < h)
    return _Grid(w, h, bool(state.wrap), obstacles)


# --------------------------------------------------------------------------- validation

def _is_cell(c: object) -> bool:
    return (
        isinstance(c, tuple)
        and len(c) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) for v in c)
    )


def _torus_adjacent(a: Cell, b: Cell, w: int, h: int) -> bool:
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    return min(dx, w - dx) + min(dy, h - dy) == 1


def validate_state(state: GameState, *, require_contiguous: bool = True, wrap_body: bool = False) -> list[str]:
    """Return a list of problems; empty means the state is plannable.

    ``wrap_body``: body segments may also be adjacent across an edge (a body that crossed the edge under a wrap
    helmet stays there after the walls are solid again; only the head's moves follow ``state.wrap``)."""
    problems: list[str] = []
    w, h = state.width, state.height
    if not (isinstance(w, int) and isinstance(h, int)) or isinstance(w, bool) or isinstance(h, bool):
        return ["width/height must be ints"]
    if w < 1 or h < 1:
        return [f"grid size must be positive, got {w}x{h}"]
    if not isinstance(state.direction, Direction):
        problems.append(f"direction must be Direction, got {state.direction!r}")
    snake = tuple(state.snake)
    if not snake:
        problems.append("snake is empty")
        return problems
    bad = [c for c in snake if not _is_cell(c)]
    if bad:
        problems.append(f"malformed snake cells: {bad[:3]}")
        return problems
    oob = [c for c in snake if not (0 <= c[0] < w and 0 <= c[1] < h)]
    if oob:
        problems.append(f"snake cells out of bounds: {oob[:3]}")
        return problems
    if len(set(snake)) != len(snake):
        problems.append("snake has duplicate cells (self-overlap)")
    if not all(_is_cell(c) for c in state.obstacles) or not all(_is_cell(c) for c in state.food):
        problems.append("malformed obstacle/food cells")
        return problems
    hit = set(snake) & set(state.obstacles)
    if hit:
        problems.append(f"snake overlaps obstacles: {sorted(hit)[:3]}")
    if require_contiguous and len(snake) > 1:
        grid = _grid_of(state)
        for i, (a, b) in enumerate(zip(snake, snake[1:])):
            if grid.direction_between(a, b) is None and not (wrap_body and _torus_adjacent(a, b, w, h)):
                problems.append(f"snake not contiguous between index {i} {a} and {i + 1} {b}")
                break
    return problems


# --------------------------------------------------------------------------- simulation

# The cell the tail occupies when the head moves is solid (IQOS Flow: live v5 rounds 200749 / 200811 died
# turning into the tail cell; v3 entered it once in 81 rounds). Off for the generic games; the Flow planner
# switches it on while it plans (``FlowPlanner.TAIL_SOLID``).
TAIL_SOLID = False


def _advance(grid: _Grid, body: Body, pending: int, food: frozenset, d: Direction,
             growth: int) -> Optional[tuple[Body, int, bool]]:
    head = grid.step(body[0], d)
    if head is None or head in grid.obstacles:
        return None
    ate = head in food
    pending += growth if ate else 0
    if pending > 0:
        keep, pending = body, pending - 1
    else:
        keep = body[:-1]
    if head in keep or (TAIL_SOLID and head == body[-1]):
        return None
    return (head,) + keep, pending, ate


def advance(state: GameState, direction: Direction, *, growth: int = 1,
            pending: int = 0) -> Optional[tuple[Body, int, bool]]:
    """Simulate one tick. Returns (new_body, pending_growth, ate) or None on death.

    Does not apply the no-reverse rule (see ``legal_moves``).
    """
    return _advance(_grid_of(state), tuple(state.snake), pending, frozenset(state.food),
                    direction, growth)


def _forbidden(grid: _Grid, body: Body, direction: Direction) -> set:
    out = {direction.opposite}
    if len(body) > 1:
        for d in DIRECTIONS:
            if grid.step(body[0], d) == body[1]:
                out.add(d)
    return out


def _clean_food(grid: _Grid, food, body: Body) -> frozenset:
    occupied = set(body)
    return frozenset(f for f in food
                     if _is_cell(f) and grid.in_bounds(f) and f not in grid.obstacles
                     and f not in occupied)


def legal_moves(state: GameState, *, growth: int = 1) -> list[Direction]:
    """Directions that do not reverse and do not die on the next tick."""
    if validate_state(state, require_contiguous=False):
        return []
    grid = _grid_of(state)
    body = tuple(state.snake)
    food = _clean_food(grid, state.food, body)
    banned = _forbidden(grid, body, state.direction)
    return [d for d in DIRECTIONS
            if d not in banned and _advance(grid, body, 0, food, d, growth) is not None]


# --------------------------------------------------------------------------- search

@dataclass
class _Explore:
    dist: dict
    parent: dict
    reached_body: bool
    foods: list


def _explore(grid: _Grid, body: Body, pending: int, food: frozenset = frozenset(), *,
             growth: int = 0, food_terminal: bool = False, stop_on_body: bool = False,
             max_food: Optional[int] = None) -> _Explore:
    """Time-aware BFS from the head.

    Segment ``i`` of ``body`` (0 = head) is considered vacated from tick
    ``len(body) - i + pending + grown`` onward, where ``grown`` is the growth
    from food eaten earlier on the BFS-tree path to that point. Entering a
    vacated body cell means the snake can follow its own trail forever
    (cycle length >= grown body length), recorded as ``reached_body``.
    """
    n = len(body)
    seg = {c: i for i, c in enumerate(body)}
    head = body[0]
    neck = body[1] if n > 1 else None
    dist = {head: 0}
    grown = {head: 0}
    parent: dict = {}
    foods: list = []
    reached = False
    q = deque([head])
    while q:
        cur = q.popleft()
        if food_terminal and cur in food:
            continue
        t = dist[cur] + 1
        g = grown[cur]
        for nb in grid.open_neighbors(cur):
            if nb in dist:
                continue
            if t == 1 and nb == neck:
                continue  # no reversing
            i = seg.get(nb)
            if i is not None:
                if t < n - i + pending + g + (1 if TAIL_SOLID else 0):
                    continue  # still occupied; may be retried from a later layer
                reached = True
                if stop_on_body:
                    dist[nb] = t
                    parent[nb] = cur
                    return _Explore(dist, parent, True, foods)
            dist[nb] = t
            parent[nb] = cur
            grown[nb] = g + (growth if nb in food else 0)
            q.append(nb)
            if nb in food:
                foods.append(nb)
                if max_food is not None and len(foods) >= max_food:
                    return _Explore(dist, parent, reached, foods)
    return _Explore(dist, parent, reached, foods)


def _reconstruct(parent: dict, start: Cell, goal: Cell) -> Body:
    path = [goal]
    while path[-1] != start:
        path.append(parent[path[-1]])
    path.pop()
    path.reverse()
    return tuple(path)


def _is_safe(grid: _Grid, body: Body, pending: int, food: frozenset, growth: int) -> bool:
    if len(body) == 1:
        # A 1-cell snake cannot trap itself; only require some room to move on.
        return len(_explore(grid, body, pending).dist) >= 3
    return _explore(grid, body, pending, food, growth=growth, stop_on_body=True).reached_body


def _replay(grid: _Grid, body: Body, pending: int, food: frozenset, path: Body,
            growth: int) -> Optional[tuple[Body, int, frozenset]]:
    cur = body[0]
    for cell in path:
        d = grid.direction_between(cur, cell)
        if d is None:
            return None
        res = _advance(grid, body, pending, food, d, growth)
        if res is None:
            return None
        body, pending, ate = res
        if ate:
            food = food - {cell}
        cur = cell
    return body, pending, food


# --------------------------------------------------------------------------- planner

def choose_move(state: GameState, *, growth: int = 1, max_food_candidates: int = 8,
                time_budget: Optional[float] = 0.25,
                require_contiguous: bool = True) -> Plan:
    """Pick the next direction.

    ``Plan.direction`` is None for invalid states or when every move is fatal.
    ``Plan.path`` is the intended cell sequence (excluding the current head).
    ``time_budget`` (seconds, None = unlimited) only limits how many food
    candidates are safety-checked; a fallback move is always computed.
    """
    problems = validate_state(state, require_contiguous=require_contiguous)
    if problems:
        return Plan(None, (), "invalid state: " + "; ".join(problems))
    if growth < 0:
        return Plan(None, (), "invalid state: growth must be >= 0")

    deadline = time.monotonic() + time_budget if time_budget is not None else None
    grid = _grid_of(state)
    body: Body = tuple(state.snake)
    food = _clean_food(grid, state.food, body)
    banned = _forbidden(grid, body, state.direction)

    moves = []  # (direction, body1, pending1, ate)
    for d in DIRECTIONS:
        if d in banned:
            continue
        res = _advance(grid, body, 0, food, d, growth)
        if res is not None:
            moves.append((d,) + res)
    if not moves:
        return Plan(None, (), "no legal moves")

    # 1) food paths, shortest first
    candidates = []  # (length, dir_index, direction, path)
    if food:
        for d, b1, p1, ate in moves:
            if ate:
                candidates.append((1, DIRECTIONS.index(d), d, (b1[0],)))
                continue
            ex = _explore(grid, b1, p1, food, food_terminal=True, max_food=max_food_candidates)
            for f in ex.foods:
                path = (b1[0],) + _reconstruct(ex.parent, b1[0], f)
                candidates.append((len(path), DIRECTIONS.index(d), d, path))
        candidates.sort(key=lambda c: (c[0], c[1]))
        for _, _, d, path in candidates:
            if deadline is not None and time.monotonic() > deadline:
                break
            sim = _replay(grid, body, 0, food, path, growth)
            if sim is None:
                continue
            end_body, end_pending, end_food = sim
            if _is_safe(grid, end_body, end_pending, end_food, growth):
                return Plan(d, path, f"food at {path[-1]} in {len(path)} steps; tail reachable after eating")

    # 2) fallback: stay safe, maximise space, then drift toward food
    scored = []
    for d, b1, p1, ate in moves:
        food_left = food - {b1[0]} if ate else food
        ex = _explore(grid, b1, p1, food_left, growth=growth)
        area = len(ex.dist) - 1
        safe = (area >= 2) if len(b1) == 1 else ex.reached_body
        food_dist = min((ex.dist[f] for f in food_left if f in ex.dist), default=1 << 30)
        scored.append(((safe, area, -food_dist, -DIRECTIONS.index(d)), d, b1, area))
    scored.sort(key=lambda s: s[0], reverse=True)
    (safe, _, _, _), d, b1, area = scored[0]
    why = "no safe food path" if candidates else ("no reachable food" if food else "no food")
    if safe:
        return Plan(d, (b1[0],), f"{why}; safe move keeps tail reachable (area {area})")
    return Plan(d, (b1[0],), f"{why}; no safe move, maximising reachable space (area {area})")
