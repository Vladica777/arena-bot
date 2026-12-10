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
from . import planner as _planner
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
    # v4: after a meal the board is often not recognised for a few ticks (an item spawns; live v3: 41 % of
    # meals were followed by a >0.3 s gap). Prefer food paths after which the snake can go straight on for
    # EAT_RUNWAY cells, so no turn is needed while blind; accept a path up to RUNWAY_EXTRA moves longer.
    EAT_RUNWAY = 2           # 0 = v3 behaviour (kill switch)
    # v9: a body that crossed an edge under the helmet is still one body when the walls turn solid again (helmet
    # ending, or after it). v7 night: "invalid state: snake not contiguous" left 77 rounds without a plan for
    # 1214 frames; 12 deaths, 4 of the 15 worst.
    WRAP_BODY = True
    # v9: segments the tracker could not place yet (rings next to the body beyond the tracked tail: a coiled
    # body is under-counted). The caller sets ``hidden_tail``; the planner treats them as pending growth, so the
    # tracked tail cells free up that many ticks later. Live v7: 24 tail-cell deaths with a "tail reachable"
    # plan; both first live level-2 deaths were coils with the body 4+ rings longer than tracked.
    HIDDEN_TAIL = True
    HIDDEN_MAX = 8
    hidden_tail = 0

    # v10: two turns on consecutive ticks are the riskiest keys: the second one is chained before the first is
    # seen, and live it lands late 10 % of the time at L1-L2 and 21 % at L3+. Live v8: 4 of 17 deaths were such
    # turns at an edge (turn into the edge row, then the forced turn did not land) or a one-wide U (the second
    # key is the reverse of the heading before the first lands). Among safe food paths at most TIGHT_EXTRA moves
    # longer, prefer one without a tight double turn in its first TIGHT_LOOK moves.
    AVOID_TIGHT = True
    TIGHT_EXTRA = 4
    TIGHT_LOOK = 4
    # v10 safety mode (set by the caller for long snakes / high levels): a meal must leave at least
    # SAFE_AREA_K x body length free cells reachable after it, else the snake follows its tail.
    safety = False
    SAFE_AREA_K = 1.5

    def _tight(self, grid, head, heading, path) -> bool:
        """A turn followed by a turn on the next tick, where going straight after the first turn is fatal
        (wall, obstacle) or the second turn reverses the heading before the first (one-wide U)."""
        seq = [heading]
        cur = head
        for c in path[:self.TIGHT_LOOK]:
            d = grid.direction_between(cur, c)
            if d is None:
                break
            seq.append(d)
            cur = c
        cells = [head] + list(path)
        for i in range(len(seq) - 2):
            a, b, c = seq[i], seq[i + 1], seq[i + 2]
            if a is None or b == a or c == b:
                continue
            if c == a.opposite:
                return True
            nxt = grid.step(cells[i + 1], b)
            if nxt is None or nxt in grid.obstacles:
                return True
        return False

    def _untight_path(self, grid, body, heading, food, max_len):
        """Shortest path to a food cell with no tight double turn (BFS over cell, heading and the heading before
        the last turn; body cells count as free once the tail has left them). The caller validates it."""
        from collections import deque
        n_body = len(body)
        free_at = {c: n_body - i + self._p0 for i, c in enumerate(body)}
        start = (body[0], heading, None)
        parent = {start: None}
        q = deque([(start, 0)])
        while q:
            st, t = q.popleft()
            if t >= max_len:
                continue
            cell, d, a = st
            for nd in DIRECTIONS:
                if d is not None and nd == d.opposite:
                    continue
                nc = grid.step(cell, nd)
                if nc is None or nc in grid.obstacles or free_at.get(nc, 0) > t + 1:
                    continue
                turn = d is not None and nd != d
                if turn and a is not None:
                    ahead = grid.step(cell, d)
                    if nd == a.opposite or ahead is None or ahead in grid.obstacles or (
                            self.FRAGILE and free_at.get(ahead, 0) > t + 1):
                        continue
                ns = (nc, nd, d if turn else None)
                if ns in parent:
                    continue
                parent[ns] = st
                if nc in food:
                    path = []
                    cur = ns
                    while cur is not None and cur != start:
                        path.append(cur[0])
                        cur = parent[cur]
                    return tuple(reversed(path))
                q.append((ns, t + 1))
        return None

    # v11: a turn whose straight continuation is fatal OR a dead end (the body, a closed pocket) needs a second turn
    # on the very next tick. Live v8/v9: 5 of 7 "no legal moves" deaths came 1-2 moves after such a turn (a one-wide
    # U next to the body, or a turn beside a pocket); the tracked board was wide open a move earlier. The tight
    # check counts dead ends too, and tail-chase / max-space moves rank robust moves first.
    FRAGILE = True

    def _dead_end(self, grid, body, pending, food, d, growth) -> bool:
        """Going ``d`` from ``body`` is fatal, or leaves no escape (tail unreachable and less room than the body)."""
        r = _advance(grid, body, pending, food, d, growth)
        if r is None:
            return True
        ex = _explore(grid, r[0], r[1], frozenset(), growth=growth)
        return not ex.reached_body and len(ex.dist) - 1 < len(r[0])

    def _fragile_move(self, grid, body, pending, food, heading, d, growth) -> bool:
        """``d`` is a turn and going straight one more cell after it is fatal or a dead end."""
        if heading is None or d == heading:
            return False
        r = _advance(grid, body, pending, food, d, growth)
        if r is None:
            return True
        return self._dead_end(grid, r[0], r[1], food, d, growth)

    def _tight_body(self, grid, body, food, heading, path, growth) -> bool:
        """``_tight`` plus dead ends: replays the path; a turn followed by a turn where going straight after the
        first one is fatal or a dead end for the real body."""
        cur_body, pend, d0 = body, self._p0, heading
        seq = [heading]
        for c in path[:self.TIGHT_LOOK]:
            d = grid.direction_between(cur_body[0], c)
            if d is None:
                return False
            if d != seq[-1] and seq[-1] is not None:
                r = _advance(grid, cur_body, pend, food, d, growth)
                if r is None:
                    return True
                nxt = path[len(seq)] if len(seq) < len(path) else None
                d2 = grid.direction_between(r[0][0], nxt) if nxt is not None else None
                if d2 is not None and d2 != d:      # a second turn right after this one
                    if d2 == seq[-1].opposite or self._dead_end(grid, r[0], r[1], food, d, growth):
                        return True
            r = _advance(grid, cur_body, pend, food, d, growth)
            if r is None:
                return True
            cur_body, pend = r[0], r[1]
            seq.append(d)
        return False

    def _roomy(self, grid, eb, ep, growth) -> bool:
        ex = _explore(grid, eb, ep, frozenset(), growth=growth)
        return len(ex.dist) >= min(self.SAFE_AREA_K * len(eb), grid.width * grid.height - len(eb) - len(grid.obstacles))

    @property
    def _p0(self) -> int:
        return min(int(self.hidden_tail or 0), self.HIDDEN_MAX) if self.HIDDEN_TAIL else 0
    RUNWAY_EXTRA = 6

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
            need = L - k + pending + extra + (1 if _planner.TAIL_SOLID else 0)
            if food_step is not None and food_step < dk:
                need += growth
            if dk < need:
                return False
        return True

    TAIL_SOLID = True       # v6: never move into the cell the tail occupies (kill switch: False)

    def choose(self, state: GameState) -> Plan:
        t0 = time.perf_counter()
        self.stats["calls"] += 1
        solid0 = _planner.TAIL_SOLID
        _planner.TAIL_SOLID = bool(self.TAIL_SOLID)
        try:
            plan = self._choose(state)
        except Exception as exc:          # never let a planner bug kill the loop silently
            self.stats["errors"] += 1
            self.last_mode, self.last_detail = "none", f"planner error: {exc!r}"[:160]
            plan = Plan(None, (), self.last_detail)
        finally:
            _planner.TAIL_SOLID = solid0
        dt = time.perf_counter() - t0
        self.stats["total_s"] += dt
        self.last_ms = dt * 1000.0
        return plan

    __call__ = choose

    def _choose(self, state: GameState) -> Plan:
        self.last_candidates = []
        problems = validate_state(state, wrap_body=self.WRAP_BODY)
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
            res = _advance(grid, body, self._p0, food, d, growth)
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
        cycles = self._get_cycles(grid.width, grid.height, grid.obstacles) if not grid.wrap and not self._p0 else []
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
            risky = None
            tight = None
            for n, _i, d, path in cands:
                if deadline is not None and time.monotonic() > deadline and (rejected or risky or tight):
                    break
                if risky is not None and n > risky[0] + self.RUNWAY_EXTRA:
                    break
                if tight is not None and n > tight[0] + self.TIGHT_EXTRA:
                    break
                sim = _replay(grid, body, self._p0, food, path, growth)
                if sim is None:
                    rejected += 1
                    continue
                eb, ep, ef = sim
                if _is_safe(grid, eb, ep, ef, growth) and info[d]["tail_ok"]:
                    if self.safety and not self._roomy(grid, eb, ep, growth):
                        rejected += 1
                        continue
                    if self.EAT_RUNWAY and not self._runway_ok(grid, body, eb, ep, path, growth):
                        if risky is None:
                            risky = (n, d, path)
                        continue
                    if self.AVOID_TIGHT and (self._tight_body(grid, body, food, state.direction, path, growth)
                                             if self.FRAGILE else self._tight(grid, body[0], state.direction, path)):
                        if tight is None:
                            tight = (n, d, path)
                        continue
                    return self._food_plan(info, moves, d, path, n, "")
                rejected += 1
            if tight is not None:
                n, d, path = tight
                alt = self._untight_path(grid, body, state.direction, food, n + self.TIGHT_EXTRA)
                if alt:
                    d2 = grid.direction_between(body[0], alt[0])
                    sim = _replay(grid, body, self._p0, food, alt, growth) if d2 in info else None
                    if sim is not None and _is_safe(grid, *sim, growth) and info[d2]["tail_ok"] and (
                            not self.safety or self._roomy(grid, sim[0], sim[1], growth)) and not (
                            self.FRAGILE and self._tight_body(grid, body, food, state.direction, alt, growth)):
                        return self._food_plan(info, moves, d2, alt, len(alt), "; avoids a tight double turn")
                return self._food_plan(info, moves, d, path, n, "; tight double turn (no alternative)")
            if risky is not None:
                alt = self._runway_path(grid, body, food, info, moves, growth, risky[0] + self.RUNWAY_EXTRA)
                if alt is not None:
                    return self._food_plan(info, moves, alt[1], alt[2], alt[0], "; straight run after the meal")
                n, d, path = risky
                return self._food_plan(info, moves, d, path, n, "; no straight run after the meal")

        # 3) tail chase: keep the tail reachable, prefer the farthest step from the tail
        robust = {d: (not self.FRAGILE or not self._fragile_move(grid, body, self._p0, food, state.direction, d, growth))
                  for d, b1, p1, ate in moves}
        ok = [(robust[d], info[d]["tail_d"], info[d]["area"], -info[d]["fd"], -DIRECTIONS.index(d), d, b1)
              for d, b1, p1, ate in moves if info[d]["tail_ok"]]
        if ok:
            ok.sort(reverse=True)
            best = ok[0][1:]
            self._cands_from(info, moves, "tail chase", best[4])
            self.last_mode = "tail"
            self.last_detail = (f"{'no safe food path' if food else 'no food'}; chase tail "
                                f"(tail dist {best[0]}, area {best[1]})")
            return Plan(best[4], (best[5][0],), self.last_detail)

        # 4) last resort: maximise reachable space
        sc = sorted(((robust[d], info[d]["area"], -info[d]["fd"], -DIRECTIONS.index(d), d, b1)
                     for d, b1, p1, ate in moves), reverse=True)
        best = sc[0][1:]
        self._cands_from(info, moves, "max space", best[3])
        self.last_mode = "space"
        self.last_detail = f"no move keeps the tail reachable; max area {best[0]}"
        return Plan(best[3], (best[4][0],), self.last_detail)

    def choose_item(self, state: GameState, cell) -> Plan:
        """Plan to a bonus item as the only target. The straight-run rule is for meals only (a meal spawns
        the next item, which is what blinds the recogniser); picking up an item spawns nothing."""
        from dataclasses import replace as _dc_replace
        keep = self.EAT_RUNWAY
        self.EAT_RUNWAY = 0
        try:
            return self.choose(_dc_replace(state, food=frozenset([cell]),
                                           obstacles=frozenset(state.obstacles) - {cell}))
        finally:
            self.EAT_RUNWAY = keep

    def _food_plan(self, info, moves, d, path, n, note):
        self._cands_from(info, moves, "food path ok", d)
        self.last_mode = "food"
        self.last_detail = f"food at {path[-1]} in {n} steps; tail reachable after eating{note}"
        return Plan(d, path, self.last_detail)

    def _runway_ok(self, grid, body, eb, ep, path, growth) -> bool:
        """After the meal the snake can keep its heading for ``EAT_RUNWAY`` cells."""
        prev = path[-2] if len(path) > 1 else body[0]
        last = grid.direction_between(prev, path[-1])
        if last is None:
            return True
        b, p = eb, ep
        for _ in range(self.EAT_RUNWAY):
            res = _advance(grid, b, p, frozenset(), last, growth)
            if res is None:
                return False
            b, p, _ate = res
        return True

    def _runway_path(self, grid, body, food, info, moves, growth, max_len):
        """Shortest tail-safe food path that enters the food from a side with a straight run after it."""
        from dataclasses import replace as _dc_replace
        best = None
        for f in food:
            for d_in in DIRECTIONS:
                n_cell = grid.step(f, d_in.opposite)        # approach cell: entering f heading d_in
                if n_cell is None or n_cell in grid.obstacles or n_cell == body[0]:
                    continue
                g2 = _dc_replace(grid, obstacles=grid.obstacles | (food - {n_cell}))
                ex = _explore(g2, body, self._p0, frozenset([n_cell]), food_terminal=True, max_food=1)
                if n_cell not in ex.dist:
                    continue
                path = _reconstruct(ex.parent, body[0], n_cell) + (f,)
                if len(path) > max_len or (best is not None and len(path) >= best[0]):
                    continue
                d = grid.direction_between(body[0], path[0])
                if d is None or d not in info or not info[d]["tail_ok"]:
                    continue
                sim = _replay(grid, body, self._p0, food, path, growth)
                if sim is None:
                    continue
                eb, ep, ef = sim
                if not _is_safe(grid, eb, ep, ef, growth) or not self._runway_ok(grid, body, eb, ep, path, growth):
                    continue
                best = (len(path), d, path)
        return best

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
