"""Safety tests for the Snake planner v1 (arena_bot.flow_planner). No GUI, no screen, no keyboard."""
import os
import random
import sys
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from arena_bot.flow_planner import FlowPlanner, cycle_index, hamiltonian_cycles  # noqa: E402
from arena_bot.model import Direction, GameState  # noqa: E402
from arena_bot.planner import _explore, _grid_of, _is_safe, advance  # noqa: E402

DELTA = {Direction.UP: (0, -1), Direction.RIGHT: (1, 0), Direction.DOWN: (0, 1), Direction.LEFT: (-1, 0)}


def step(state, d, growth=1):
    """(next body, ate) or None on death, using the planner's movement model."""
    res = advance(state, d, growth=growth)
    return None if res is None else (res[0], res[2])


def random_states(n, w=21, h=14, seed=7, max_ticks=1500):
    """Board states reached by playing random-but-legal snakes with growth."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        body = ((3, h // 2), (2, h // 2), (1, h // 2))
        d = Direction.RIGHT
        food = None
        for _ in range(rng.randint(10, max_ticks)):
            if food is None or food in body:
                free = [(x, y) for x in range(w) for y in range(h) if (x, y) not in body]
                if not free:
                    break
                food = rng.choice(free)
            st = GameState(w, h, body, frozenset([food]), frozenset(), d)
            opts = [k for k in Direction if k != d.opposite and step(st, k) is not None]
            if not opts:
                break
            # biased toward food so the snake grows
            opts.sort(key=lambda k: abs(st.neighbor(body[0], k)[0] - food[0]) + abs(st.neighbor(body[0], k)[1] - food[1]))
            k = opts[0] if rng.random() < .7 else rng.choice(opts)
            nb, ate = step(st, k)
            body, d = nb, k
            if ate:
                food = None
        free = [(x, y) for x in range(w) for y in range(h) if (x, y) not in body]
        if free:
            out.append(GameState(w, h, body, frozenset([rng.choice(free)]), frozenset(), d))
    return out


class CycleTests(unittest.TestCase):
    def check_cycle(self, order, w, h, missing=0):
        self.assertEqual(len(order), w * h - missing)
        self.assertEqual(len(set(order)), len(order))
        for a, b in zip(order, order[1:] + order[:1]):
            self.assertEqual(abs(a[0] - b[0]) + abs(a[1] - b[1]), 1, (a, b))
            self.assertTrue(0 <= a[0] < w and 0 <= a[1] < h)

    def test_even_grids_have_full_cycle(self):
        for w, h in [(21, 14), (20, 15), (6, 5), (4, 4), (2, 2), (40, 39), (5, 8)]:
            cycles = hamiltonian_cycles(w, h)
            self.assertEqual(len(cycles), 1, (w, h))
            self.check_cycle(cycles[0], w, h)

    def test_odd_grids_use_all_but_one_cell_cycles(self):
        for w, h in [(21, 17), (21, 15), (5, 5), (3, 3), (39, 39)]:
            cycles = hamiltonian_cycles(w, h)
            self.assertEqual(len(cycles), 2, (w, h))
            for c in cycles:
                self.check_cycle(c, w, h, missing=1)
            omitted = [set((x, y) for x in range(w) for y in range(h)) - set(c) for c in cycles]
            self.assertNotEqual(omitted[0], omitted[1])

    def test_degenerate(self):
        self.assertEqual(hamiltonian_cycles(1, 9), [])
        self.assertEqual(hamiltonian_cycles(3, 1), [])


class SafetyTests(unittest.TestCase):
    def test_never_fatal_or_reverse_when_a_safe_move_exists(self):
        for w, h in [(21, 14), (21, 17)]:
            planner = FlowPlanner()
            for st in random_states(120, w, h, seed=w * h):
                plan = planner.choose(st)
                legal = [d for d in Direction
                         if d != st.direction.opposite and step(st, d) is not None
                         and (len(st.snake) < 2 or st.neighbor(st.snake[0], d) != st.snake[1])]
                if not legal:
                    self.assertIsNone(plan.direction)
                    continue
                self.assertIsNotNone(plan.direction, planner.last_detail)
                self.assertNotEqual(plan.direction, st.direction.opposite)
                self.assertIn(plan.direction, legal, planner.last_detail)
                nxt = st.neighbor(st.snake[0], plan.direction)
                self.assertIsNotNone(nxt)
                self.assertTrue(nxt not in st.snake[:-1] or nxt == st.snake[-1])

    def test_tail_vacated_this_tick_is_allowed(self):
        # 2x2 block: the only non-reversing move is into the current tail cell.
        st = GameState(6, 6, ((1, 1), (1, 2), (2, 2), (2, 1)), frozenset([(5, 5)]), frozenset(), Direction.UP)
        plan = FlowPlanner().choose(st)
        self.assertIsNotNone(plan.direction)
        nxt = st.neighbor(st.snake[0], plan.direction)
        self.assertNotIn(nxt, st.snake[1:-1])

    def test_all_moves_fatal_returns_none(self):
        # Head in a corner facing the wall, body blocks the only side.
        st = GameState(5, 5, ((0, 0), (1, 0), (1, 1), (0, 1), (0, 2)), frozenset([(4, 4)]), frozenset(),
                       Direction.LEFT)
        plan = FlowPlanner().choose(st)
        self.assertIsNone(plan.direction)

    def test_food_trap_is_refused(self):
        # Food in a dead-end pocket: eating it would seal the head away from the tail.
        # Pocket at (0,0)-(0,1) enclosed by a long body; greedy would go up the pocket.
        body = ((0, 2), (1, 2), (1, 1), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (5, 1), (5, 2), (5, 3),
                (5, 4), (4, 4), (3, 4), (2, 4), (1, 4), (0, 4), (0, 3))
        st = GameState(8, 6, body, frozenset([(0, 0)]), frozenset(), Direction.LEFT)
        planner = FlowPlanner(cycle_from=2.0)          # force the BFS/virtual-snake path
        plan = planner.choose(st)
        self.assertIsNotNone(plan.direction)
        if planner.last_mode == "food":
            # whatever food path it takes, the post-meal snake must still reach its tail
            grid = _grid_of(st)
            cur, pending = body, 0
            for cell in plan.path:
                d = next(k for k in Direction if st.neighbor(cur[0], k) == cell)
                r = advance(GameState(8, 6, cur, frozenset([(0, 0)]), frozenset(), d), d, pending=pending)
                self.assertIsNotNone(r)
                cur, pending, _ = r
            self.assertTrue(_is_safe(grid, cur, pending, frozenset(), 1))

    def test_virtual_snake_check_rejects_sealing_meal(self):
        # The only shortest food path ends in a 1-cell pocket that closes behind the head.
        w, h = 7, 5
        body = ((3, 2), (2, 2), (2, 1), (2, 0), (3, 0), (4, 0), (5, 0), (5, 1), (5, 2), (5, 3), (5, 4),
                (4, 4), (3, 4), (2, 4))
        st = GameState(w, h, body, frozenset([(3, 1)]), frozenset(), Direction.RIGHT)
        planner = FlowPlanner(cycle_from=2.0)
        plan = planner.choose(st)
        self.assertIsNotNone(plan.direction)
        if planner.last_mode == "food":
            # replay the plan's path and require tail reachability afterwards
            cur = body
            pending = 0
            grid = _grid_of(st)
            for cell in plan.path:
                d = next(k for k in Direction if st.neighbor(cur[0], k) == cell)
                r = advance(GameState(w, h, cur, frozenset([(3, 1)]), frozenset(), d), d, pending=pending)
                self.assertIsNotNone(r)
                cur, pending, _ = r
            self.assertTrue(_explore(grid, cur, pending, stop_on_body=True).reached_body)

    def test_deterministic(self):
        states = random_states(30, seed=3)
        a = [FlowPlanner().choose(s) for s in states]
        b = [FlowPlanner().choose(s) for s in states]
        self.assertEqual([p.direction for p in a], [p.direction for p in b])

    def test_cycle_mode_never_breaks_cycle_order(self):
        # Once cycle-safe, every chosen move keeps the state cycle-safe (the shortcut
        # never jumps past the tail), so a long game on 6x6 must fill the board.
        w, h = 6, 6
        rng = random.Random(1)
        order = hamiltonian_cycles(w, h)[0]
        idx = cycle_index(order)
        body = ((2, 0), (1, 0), (0, 0))
        d = Direction.RIGHT
        planner = FlowPlanner(cycle_from=0.0)
        food = (4, 4)
        pending = 0
        for _ in range(4000):
            st = GameState(w, h, body, frozenset([food]), frozenset(), d)
            plan = planner.choose(st)
            self.assertIsNotNone(plan.direction, planner.last_detail)
            r = advance(st, plan.direction, pending=pending)
            self.assertIsNotNone(r, (planner.last_mode, planner.last_detail, body))
            body, pending, ate = r
            d = plan.direction
            if planner.last_mode.startswith("ham"):
                self.assertTrue(FlowPlanner._cycle_safe(body, pending, idx, len(order), 0))
            if ate:
                free = [(x, y) for x in range(w) for y in range(h) if (x, y) not in body]
                if not free:
                    break
                food = rng.choice(free)
        self.assertEqual(len(body) + pending, w * h)

    def test_candidates_and_stats_are_json_safe(self):
        import json
        planner = FlowPlanner()
        for st in random_states(10, seed=11):
            planner.choose(st)
            json.dumps([planner.last_mode, planner.last_detail, planner.last_candidates, planner.last_ms])
            self.assertLessEqual(len(planner.last_candidates), 4)
        self.assertEqual(planner.stats["calls"], 10)
        self.assertEqual(planner.stats["errors"], 0)

    def test_budget(self):
        planner = FlowPlanner()
        states = random_states(60, seed=5)
        t0 = time.perf_counter()
        for s in states:
            planner.choose(s)
        per = (time.perf_counter() - t0) / len(states)
        self.assertLess(per, 0.05)       # loose: typical is a few ms on 21x14

    def test_invalid_state(self):
        st = GameState(5, 5, ((0, 0), (3, 3)), frozenset(), frozenset(), Direction.RIGHT)
        self.assertIsNone(FlowPlanner().choose(st).direction)


if __name__ == "__main__":
    unittest.main()
