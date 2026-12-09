"""IQOS Flow (Snake) planner v1 -- stdlib only.

Entry point: ``FlowPlanner().choose(state) -> Plan`` (same contract as
``arena_bot.planner.choose_move``: ``Plan.direction`` is None only for an
invalid state or when every move is fatal; a reversal is never returned).

Proven techniques used (no invented strategy):

* Hamiltonian cycle with safe shortcuts -- John Tapsell, Nokia 6110 snake article
  (2015 write-up + code: follow a fixed Hamiltonian cycle, take a shortcut only
  when every body segment stays "behind" the head in cycle order, never past
  the tail), and the HamiltonSolver of Chuyang Liu's ``snake`` repository
  (github.com/chuyangliu/snake). Here the shortcut test is the exact one:
  after the move, following the cycle from the new head must never reach a
  body cell before that segment has moved away (segment ``k`` of an ``L``-long
  body vacates after ``L - k + pending`` ticks; the meal on the board delays
  every segment still present when it is eaten). The plain cycle successor
  needs only that exact test; a shortcut must also leave room for
  ``SHORTCUT_MARGIN`` further meals and is allowed only while the snake fills
  less than ``SHORTCUT_MAX`` of the cycle (Tapsell also stops cutting corners
  on a half-full board). A shortcut never jumps past the food in cycle order
  (else the food falls "behind" the head and the snake circles forever).
  Among the passing moves the one with the shortest time-aware BFS distance
  to the food wins.
* Cycle construction: even rows -> serpentine with a return column, even
  columns -> the transpose. An odd x odd grid has no Hamiltonian cycle (a grid
  graph is bipartite); two cycles over all-but-one cell are used instead (one
  omits the corner (0, H-1), the other omits (1, H-2)); the planner uses the
  one that contains the food. Any obstacle inside the grid disables the cycles
  (fallback below).
* Shortest path to food + "virtual snake" safety -- the GreedySolver of the same
  ``snake`` repository and the classic Snake-bot recipe: BFS to the food, replay
  the path with the exact movement model, and accept it only when the
  post-meal snake can still reach its own tail (time-aware BFS in which body
  segment ``i`` frees up after ``len - i + pending`` ticks).
* Tail chasing fallback (same GreedySolver): when no safe food path exists,
  step to the neighbour that keeps the tail reachable and is FARTHEST from the
  tail (approximates the longest path to the tail, buys time for the board to
  open up).
* Flood fill (reachable area) as the last resort and as a tie-breaker.

Mode policy (``last_mode``):
  (rounds are timed, so a short snake -- below ``CYCLE_FROM`` of the cycle --
  skips cycle mode and goes straight for the food with the 'food' rule)
  'ham'/'ham_shortcut'  a cycle exists and at least one legal move passes the
                        cycle-safety test: pick the passing move closest to food
                        ('ham' when it is the plain cycle successor).
  'food'                no cycle-safe move (obstacles on the board, the start of a
                        round, a body that is not in cycle order yet, ...): BFS
                        food path + virtual snake.
  'tail'                no safe food path: tail chase.
  'space'               nothing keeps the tail reachable: maximise flood fill.

Input lag is handled by the caller: the runtime plans on the input-delay
forecast (``InputTiming.forecast``) and sends one key per acknowledged tick.
"""
from __future__ import annotations

import time
from typing import Optional

from .model import Direction, GameState, Plan
from .planner import (DIRECTIONS, _advance, _clean_food, _explore, _forbidden, _grid_of,
                      _is_safe, _reconstruct, _replay, validate_state)

__all__ = ["FlowPlanner", "hamiltonian_cycles", "cycle_index"]

_INF = 1 << 30


# --------------------------------------------------------------------------- cycles

def _serpentine_even_rows(w: int, h: int) -> list:
    """Hamiltonian cycle for even ``h`` (rows): row 0 left->right over all columns,
    rows 1..h-1 snake over columns 1..w-1, column 0 is the way back up."""
    order = [(x, 0) for x in range(w)]
    for y in range(1, h):
        xs = range(w - 1, 0, -1) if y % 2 == 1 else range(1, w)
        order.extend((x, y) for x in xs)
    order.extend((0, y) for y in range(h - 1, 0, -1))
    return order


def _odd_cycles(w: int, h: int) -> list:
    """Two cycles over all but one cell of an odd x odd grid (w, h >= 3)."""
    base = _serpentine_even_rows(w, h - 1)          # rows 0..h-2 (h-1 is even)
    y2, y3 = h - 2, h - 1
    out = []
    # Row h-2 runs right->left; the edge (x,y2)->(x-1,y2) is replaced by a detour
    # through (x,y3),(x-1,y3) for x = w-1, w-3, ..., 2 -> row h-1 except (0,y3).
    a = []
    for c in base:
        a.append(c)
        if c[1] == y2 and c[0] >= 2 and (w - 1 - c[0]) % 2 == 0:
            a.extend([(c[0], y3), (c[0] - 1, y3)])
    out.append(a)
    # Variant: (1,y3)->(0,y3)->(0,y2) instead of (1,y3)->(1,y2)->(0,y2).
    b = [c for c in a if c != (1, y2)]
    i = b.index((1, y3))
    b.insert(i + 1, (0, y3))
    out.append(b)
    return out


def _valid_cycle(order: list) -> bool:
    if len(set(order)) != len(order) or len(order) < 4:
        return False
    for a, b in zip(order, order[1:] + order[:1]):
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
            return False
    return True


def hamiltonian_cycles(w: int, h: int) -> list:
    """Cycles (lists of cells in order) usable on a w x h grid without obstacles.

    One full cycle when w or h is even; two all-but-one-cell cycles when both
    are odd; [] for degenerate sizes."""
    if w < 2 or h < 2:
        return []
    if h % 2 == 0:
        cyc = [_serpentine_even_rows(w, h)]
    elif w % 2 == 0:
        cyc = [[(y, x) for (x, y) in _serpentine_even_rows(h, w)]]
    elif w >= 3 and h >= 3:
        cyc = _odd_cycles(w, h)
    else:
        return []
    return [c for c in cyc if _valid_cycle(c)]


def cycle_index(order: list) -> dict:
    return {c: i for i, c in enumerate(order)}


# --------------------------------------------------------------------------- planner

class FlowPlanner:
    # Cycle mode starts once the snake fills this fraction of the cycle; below it the
    # BFS food path with the virtual-snake check is faster and safe enough.
    CYCLE_FROM = 0.4
    SHORTCUT_MAX = 0.5       # no shortcuts once the snake is longer than this fraction of the cycle
    SHORTCUT_MARGIN = 2      # extra meals a shortcut must leave room for

    def __init__(self, growth: int = 1, time_budget: Optional[float] = 0.03, cycle_from: Optional[float] = None):
        self.growth = growth
        self.time_budget = time_budget
        self.cycle_from = self.CYCLE_FROM if cycle_from is None else cycle_from
        self.shortcut_max = self.SHORTCUT_MAX
        self.shortcut_margin = self.SHORTCUT_MARGIN
        self._cycles_key = None
        self._cycles: list = []
        self.reset()

    def reset(self):
        self.last_mode = "none"
        self.last_detail = ""
        self.last_candidates: list = []
        self.last_ms = 0.0
        self.stats = {"calls": 0, "total_s": 0.0, "errors": 0}

    # ------------------------------------------------------------- helpers
    def _get_cycles(self, w, h, obstacles):
        key = (w, h)
        if obstacles:
            return []
        if key != self._cycles_key:
            self._cycles_key = key
            self._cycles = [(order, cycle_index(order)) for order in hamiltonian_cycles(w, h)]
        return self._cycles

    @staticmethod
    def _cycle_safe(body, pending, idx, n_cyc, growth=0, food_step=None, extra=0) -> bool:
        """True when following the cycle from body[0] can never hit the body.

        Segment ``k`` of an ``L``-long body moves away after ``L - k + pending``
        ticks; the head reaches its cell after ``d_k`` cycle steps. A meal at cycle
        step ``food_step`` delays every segment still present by ``growth``;
        ``extra`` is a safety margin for meals not on the board yet."""
        head = body[0]
        hi = idx.get(head)
        if hi is None:
            return False
        L = len(body)
        extra = min(extra, max(0, n_cyc - L - pending - (growth if food_step is not None else 0)))
        for k in range(1, L):
            ci = idx.get(body[k])
            if ci is None:
                return False
            dk = (ci - hi) % n_cyc
            need = L - k + pending + extra
            if food_step is not None and food_step < dk:
                need += growth
            if dk < need:
                return False
        return True

    def choose(self, state: GameState) -> Plan:
        t0 = time.perf_counter()
        self.stats["calls"] += 1
        try:
            plan = self._choose(state)
        except Exception as exc:          # never let a planner bug kill the loop silently
            self.stats["errors"] += 1
            self.last_mode, self.last_detail = "none", f"planner error: {exc!r}"[:160]
            plan = Plan(None, (), self.last_detail)
        dt = time.perf_counter() - t0
        self.stats["total_s"] += dt
        self.last_ms = dt * 1000.0
        return plan

    __call__ = choose

    def _choose(self, state: GameState) -> Plan:
        self.last_candidates = []
        problems = validate_state(state)
        if problems:
            self.last_mode, self.last_detail = "none", "invalid state: " + "; ".join(problems)
            return Plan(None, (), self.last_detail)
        growth = self.growth
        grid = _grid_of(state)
        body = tuple(state.snake)
        food = _clean_food(grid, state.food, body)
        banned = _forbidden(grid, body, state.direction)
        moves = []                      # (d, body1, pending1, ate)
        for d in DIRECTIONS:
            if d in banned:
                continue
            res = _advance(grid, body, 0, food, d, growth)
            if res is not None:
                moves.append((d,) + res)
        if not moves:
            self.last_mode, self.last_detail = "none", "no legal moves"
            return Plan(None, (), "no legal moves")

        # per-move BFS facts (time-aware): food distance, area, tail reachability
        info = {}
        for d, b1, p1, ate in moves:
            left = food - {b1[0]} if ate else food
            ex = _explore(grid, b1, p1, left, growth=growth)
            fd = 0 if ate else min((ex.dist[f] for f in left if f in ex.dist), default=_INF)
            tail_ok = (len(ex.dist) >= 3) if len(b1) == 1 else ex.reached_body
            tail_d = ex.dist.get(b1[-1], -1) if len(b1) > 1 else 0
            info[d] = dict(fd=fd, area=len(ex.dist) - 1, tail_ok=tail_ok, tail_d=tail_d, ate=ate)

        # 1) Hamiltonian cycle mode
        cycles = self._get_cycles(grid.width, grid.height, grid.obstacles) if not grid.wrap else []
        if cycles and len(body) < self.cycle_from * len(cycles[0][0]):
            cycles = []
        if cycles:
            # Prefer the cycle that contains the food (odd grids have two variants).
            ordered = sorted(cycles, key=lambda c: 0 if all(f in c[1] for f in food) else 1)
            for order, idx in ordered:
                n_cyc = len(order)
                hi = idx.get(body[0])
                succ = order[(hi + 1) % n_cyc] if hi is not None else None
                # Never shortcut past the food in cycle order (otherwise the food ends up
                # "behind" the head and the snake can circle forever without eating).
                limit = min(((idx[f] - hi) % n_cyc for f in food if f in idx), default=n_cyc) \
                    if hi is not None else n_cyc
                safe = []
                for d, b1, p1, ate in moves:
                    ni = idx.get(b1[0])
                    if hi is not None and ni is not None and (ni - hi) % n_cyc > limit:
                        continue
                    left = [f for f in food if f in idx and f != b1[0]]
                    fstep = min(((idx[f] - ni) % n_cyc for f in left), default=None) if ni is not None else None
                    plain = b1[0] == succ
                    if plain:
                        # the plain successor never makes the ordering worse: exact check
                        ok = self._cycle_safe(b1, p1, idx, n_cyc, growth, fstep, 0)
                    else:
                        ok = (len(b1) <= self.shortcut_max * n_cyc
                              and self._cycle_safe(b1, p1, idx, n_cyc, growth, fstep, self.shortcut_margin * growth))
                    if ok:
                        fi = info[d]
                        cd = min(((idx[f] - idx[b1[0]]) % n_cyc for f in food if f in idx), default=_INF)
                        safe.append(((fi["fd"], cd, -fi["area"], DIRECTIONS.index(d)), d, b1))
                if safe:
                    safe.sort(key=lambda s: s[0])
                    self.last_candidates = [[s[1].value, [min(s[0][0], 9999), min(s[0][1], 9999)],
                                             "cycle-safe"] for s in safe[:4]]
                    for d, b1, p1, ate in moves:
                        if all(d != s[1] for s in safe):
                            self.last_candidates.append([d.value, None, "breaks cycle order"])
                    self.last_candidates = self.last_candidates[:4]
                    key, d, b1 = safe[0]
                    plain = b1[0] == succ
                    self.last_mode = "ham" if plain else "ham_shortcut"
                    fdist = "none" if key[0] >= _INF else str(key[0])
                    self.last_detail = (f"{'cycle' if plain else 'shortcut'}; food dist {fdist}; "
                                        f"{len(safe)}/{len(moves)} moves cycle-safe; cycle {n_cyc}")
                    return Plan(d, (b1[0],), self.last_detail)

        # 2) shortest safe food path + virtual snake (tail reachable after eating)
        deadline = time.monotonic() + self.time_budget if self.time_budget is not None else None
        if food:
            cands = []
            for d, b1, p1, ate in moves:
                if ate:
                    cands.append((1, DIRECTIONS.index(d), d, (b1[0],)))
                    continue
                ex = _explore(grid, b1, p1, food, food_terminal=True, max_food=4)
                for f in ex.foods:
                    path = (b1[0],) + _reconstruct(ex.parent, b1[0], f)
                    cands.append((len(path), DIRECTIONS.index(d), d, path))
            cands.sort(key=lambda c: (c[0], c[1]))
            rejected = 0
            for n, _i, d, path in cands:
                if deadline is not None and time.monotonic() > deadline and rejected:
                    break
                sim = _replay(grid, body, 0, food, path, growth)
                if sim is None:
                    rejected += 1
                    continue
                eb, ep, ef = sim
                if _is_safe(grid, eb, ep, ef, growth) and info[d]["tail_ok"]:
                    self._cands_from(info, moves, "food path ok" , d)
                    self.last_mode = "food"
                    self.last_detail = f"food at {path[-1]} in {n} steps; tail reachable after eating"
                    return Plan(d, path, self.last_detail)
                rejected += 1

        # 3) tail chase: keep the tail reachable, prefer the farthest step from the tail
        ok = [(info[d]["tail_d"], info[d]["area"], -info[d]["fd"], -DIRECTIONS.index(d), d, b1)
              for d, b1, p1, ate in moves if info[d]["tail_ok"]]
        if ok:
            ok.sort(reverse=True)
            best = ok[0]
            self._cands_from(info, moves, "tail chase", best[4])
            self.last_mode = "tail"
            self.last_detail = (f"{'no safe food path' if food else 'no food'}; chase tail "
                                f"(tail dist {best[0]}, area {best[1]})")
            return Plan(best[4], (best[5][0],), self.last_detail)

        # 4) last resort: maximise reachable space
        sc = sorted(((info[d]["area"], -info[d]["fd"], -DIRECTIONS.index(d), d, b1)
                     for d, b1, p1, ate in moves), reverse=True)
        best = sc[0]
        self._cands_from(info, moves, "max space", best[3])
        self.last_mode = "space"
        self.last_detail = f"no move keeps the tail reachable; max area {best[0]}"
        return Plan(best[3], (best[4][0],), self.last_detail)

    def _cands_from(self, info, moves, note, chosen):
        rows = []
        for d, *_ in moves:
            fi = info[d]
            rows.append([d.value, [min(fi["fd"], 9999), fi["area"], fi["tail_d"]],
                         (note + " *" if d == chosen else ("tail ok" if fi["tail_ok"] else "tail lost"))])
        self.last_candidates = rows[:4]


def choose_move_v1(state: GameState, planner: Optional[FlowPlanner] = None) -> Plan:
    """Functional wrapper (a fresh planner unless one is given)."""
    return (planner or FlowPlanner()).choose(state)
