from __future__ import annotations

import random
import time
import unittest

from arena_bot.model import Direction, GameState
from arena_bot.planner import advance, choose_move, legal_moves, validate_state

U, R, D, L = Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT


def gs(w, h, snake, food=(), obstacles=(), direction=R, wrap=False):
    return GameState(width=w, height=h, snake=tuple(snake), food=frozenset(food),
                     obstacles=frozenset(obstacles), direction=direction, wrap=wrap)


class BasicMoves(unittest.TestCase):
    def test_eats_adjacent_food(self):
        p = choose_move(gs(5, 5, [(2, 2), (1, 2)], food=[(3, 2)]))
        self.assertEqual(p.direction, R)
        self.assertEqual(p.path, ((3, 2),))
        self.assertIn("food", p.reason)

    def test_never_reverses(self):
        # food directly behind a length-1 snake heading right
        p = choose_move(gs(5, 5, [(2, 2)], food=[(1, 2)], direction=R))
        self.assertNotEqual(p.direction, L)
        self.assertNotIn(L, legal_moves(gs(5, 5, [(2, 2)], direction=R)))

    def test_routes_around_obstacles(self):
        wall = [(2, y) for y in range(0, 4)]
        p = choose_move(gs(5, 5, [(0, 0), (0, 1)], food=[(4, 0)], obstacles=wall, direction=U))
        self.assertEqual(p.path[-1], (4, 0))
        self.assertTrue(all(c not in wall for c in p.path))

    def test_multi_food_prefers_nearest(self):
        p = choose_move(gs(10, 10, [(5, 5), (4, 5)], food=[(9, 9), (5, 3), (0, 0)]))
        self.assertEqual(p.path[-1], (5, 3))


class Safety(unittest.TestCase):
    # Dead-end corridor on row 0: x=0..3, sealed below by obstacles at x=0..3.
    POCKET = [(0, 1), (1, 1), (2, 1), (3, 1)]
    SNAKE = [(4, 0), (5, 0), (5, 1), (5, 2)]

    def test_trapped_food_is_avoided(self):
        s = gs(7, 5, self.SNAKE, food=[(0, 0)], obstacles=self.POCKET, direction=L)
        p = choose_move(s)
        self.assertEqual(p.direction, D)
        self.assertNotIn("food at", p.reason)

    def test_trapped_food_skipped_for_safe_food(self):
        s = gs(7, 5, self.SNAKE, food=[(0, 0), (4, 4)], obstacles=self.POCKET, direction=L)
        p = choose_move(s)
        self.assertEqual(p.direction, D)
        self.assertEqual(p.path[-1], (4, 4))

    def test_avoids_dead_end_pocket_without_food(self):
        obstacles = [(0, 1), (1, 1), (0, 3), (1, 3)]
        p = choose_move(gs(5, 5, [(2, 2), (2, 3), (2, 4)], obstacles=obstacles, direction=U))
        self.assertIn(p.direction, (U, R))


class TailAndGrowth(unittest.TestCase):
    # 2x2 board fully occupied: the only move is into the tail cell.
    LOOP = [(0, 0), (1, 0), (1, 1), (0, 1)]

    def test_moving_into_vacating_tail_is_legal(self):
        s = gs(2, 2, self.LOOP, direction=L)
        self.assertEqual(legal_moves(s), [D])
        p = choose_move(s)
        self.assertEqual(p.direction, D)
        self.assertIn("safe move", p.reason)

    def test_path_through_cells_tail_will_vacate(self):
        # Body forms a full-height wall at x=2; food is only reachable after the
        # tail end of that wall has moved away.
        s = gs(5, 3, [(1, 2), (2, 2), (2, 1), (2, 0)], food=[(3, 0)], direction=L)
        p = choose_move(s)
        self.assertEqual(p.direction, U)
        self.assertEqual(p.path[-1], (3, 0))
        self.assertEqual(len(p.path), 4)

    def test_growth_keeps_tail_occupied(self):
        s = gs(2, 2, self.LOOP, direction=L)
        self.assertIsNotNone(advance(s, D))
        self.assertIsNone(advance(s, D, pending=1))

    def test_growth_collision_after_eating(self):
        # Last free cell holds food and eating is the only legal move.
        s = gs(2, 2, [(1, 1), (1, 0), (0, 0)], food=[(0, 1)], direction=D)
        ok = choose_move(s, growth=1)  # tail moves on the next tick
        self.assertEqual(ok.direction, L)
        self.assertIn("food at", ok.reason)
        bad = choose_move(s, growth=2)  # tail is frozen one more tick -> collision
        self.assertEqual(bad.direction, L)
        self.assertIn("no safe move", bad.reason)

    def test_food_on_escape_route_counts_as_growth(self):
        # Regression (found in wrap self-play): the escape route's first cell holds
        # food, so the trailing segment it aims for vacates one tick too late.
        from arena_bot import planner as P
        body = ((2, 0), (1, 0), (1, 1), (1, 2), (0, 2), (0, 1))
        grid = P._Grid(3, 3, False, frozenset())
        self.assertTrue(P._is_safe(grid, body, 0, frozenset(), 1))
        self.assertFalse(P._is_safe(grid, body, 0, frozenset({(2, 1)}), 1))
        p = choose_move(gs(3, 3, body, food=[(2, 1)], direction=R))
        self.assertEqual(p.direction, D)  # only legal move
        self.assertIn("no safe move", p.reason)

    def test_eating_blocks_tail_cell_same_tick(self):
        body, pending, ate = advance(gs(5, 5, [(1, 1), (0, 1)], food=[(2, 1)]), R)
        self.assertTrue(ate)
        self.assertEqual(body, ((2, 1), (1, 1), (0, 1)))
        self.assertEqual(pending, 0)


class Wrap(unittest.TestCase):
    def test_wraps_to_food(self):
        s = gs(6, 3, [(5, 1), (4, 1)], food=[(0, 1)], wrap=True)
        p = choose_move(s)
        self.assertEqual(p.direction, R)
        self.assertEqual(p.path, ((0, 1),))

    def test_bounded_wall_is_fatal(self):
        s = gs(6, 3, [(5, 1), (4, 1)], food=[(0, 1)], wrap=False)
        self.assertNotIn(R, legal_moves(s))
        self.assertNotEqual(choose_move(s).direction, R)

    def test_wrapped_snake_is_contiguous(self):
        s = gs(4, 4, [(0, 0), (3, 0), (2, 0)], wrap=True)
        self.assertEqual(validate_state(s), [])
        self.assertTrue(validate_state(gs(4, 4, [(0, 0), (3, 0), (2, 0)], wrap=False)))


class InvalidAndStuck(unittest.TestCase):
    def assertInvalid(self, s):
        p = choose_move(s)
        self.assertIsNone(p.direction)
        self.assertTrue(p.reason.startswith("invalid state"), p.reason)

    def test_invalid_states(self):
        self.assertInvalid(gs(5, 5, []))
        self.assertInvalid(gs(0, 5, [(0, 0)]))
        self.assertInvalid(gs(5, 5, [(5, 0)]))
        self.assertInvalid(gs(5, 5, [(1, 1), (3, 1)]))           # gap
        self.assertInvalid(gs(5, 5, [(1, 1), (2, 1), (1, 1)]))   # duplicate
        self.assertInvalid(gs(5, 5, [(1, 1)], obstacles=[(1, 1)]))
        self.assertInvalid(GameState(5, 5, ((1, 1),), direction="up"))

    def test_noisy_food_is_ignored_not_fatal(self):
        s = gs(5, 5, [(2, 2), (1, 2)], food=[(2, 2), (9, 9), (4, 4)], obstacles=[(4, 4)])
        p = choose_move(s)
        self.assertIsNotNone(p.direction)
        self.assertIn("no food", p.reason)

    def test_no_legal_moves(self):
        s = gs(3, 3, [(0, 0), (0, 1), (0, 2)], obstacles=[(1, 0)], direction=U)
        self.assertEqual(legal_moves(s), [])
        p = choose_move(s)
        self.assertIsNone(p.direction)
        self.assertEqual(p.reason, "no legal moves")


class Performance(unittest.TestCase):
    def test_30x30_long_snake_many_food(self):
        # Serpentine snake filling ~2/3 of a 30x30 board.
        cells = []
        for y in range(20):
            xs = range(30) if y % 2 == 0 else range(29, -1, -1)
            cells.extend((x, y) for x in xs)
        snake = list(reversed(cells))  # head at (0,19)... last row written
        food = [(x, y) for x in range(0, 30, 3) for y in range(21, 30, 2)]
        s = gs(30, 30, snake, food=food, direction=Direction.LEFT)
        t0 = time.perf_counter()
        p = choose_move(s, time_budget=None)
        elapsed = time.perf_counter() - t0
        self.assertIsNotNone(p.direction)
        self.assertLess(elapsed, 1.0)

    def test_self_play_never_picks_illegal_move(self):
        rng = random.Random(1234)
        w = h = 12
        snake = [(5, 5), (4, 5), (3, 5)]
        direction = R
        free = lambda: [(x, y) for x in range(w) for y in range(h) if (x, y) not in snake]
        food = {rng.choice(free())}
        eaten = 0
        for _ in range(1500):
            s = gs(w, h, snake, food=food, direction=direction)
            p = choose_move(s)
            if p.direction is None:
                break
            self.assertIn(p.direction, legal_moves(s))
            body, _, ate = advance(s, p.direction)
            snake, direction = list(body), p.direction
            if ate:
                eaten += 1
                food = set(food) - {snake[0]}
                if not free():
                    break
                food.add(rng.choice(free()))
        self.assertGreater(eaten, 20)


if __name__ == "__main__":
    unittest.main()
