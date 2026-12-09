"""Tests for arena_bot.maze (Pac-Man-style core) on local, synthetic boards only.

Nothing here says the recognizer or planner is calibrated for any real game.
"""
from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from arena_bot.maze import (
    DEFAULT_ENEMY, MAZE_PALETTE, REACH_CAP, MazeGame, MazeObservation, MazeState, MazeVision,
    MazeVisionConfig, _bfs, _race, choose_maze_move,
)
from arena_bot.model import Direction


def board(text: str, direction: Direction = Direction.RIGHT, wrap: bool = False) -> MazeState:
    """ASCII board: '#' wall, '.' pellet, 'P' player, 'E' enemy, ' ' empty."""
    lines = text.strip("\n").splitlines()
    width = max(len(line) for line in lines)
    walls, pellets, enemies, player = set(), set(), set(), None
    for y, line in enumerate(lines):
        for x, ch in enumerate(line.ljust(width)):
            if ch == "#":
                walls.add((x, y))
            elif ch == ".":
                pellets.add((x, y))
            elif ch == "E":
                enemies.add((x, y))
            elif ch == "P":
                player = (x, y)
    assert player is not None
    return MazeState(width, len(lines), player, frozenset(pellets), frozenset(walls),
                     frozenset(enemies), direction, wrap, 0.0)


def visible(game: MazeGame) -> tuple:
    """What a frame can show: pellets under enemies are hidden."""
    return (game.player, frozenset(game.pellets) - set(game.enemies), frozenset(game.walls),
            frozenset(game.enemies))


def seen(state: MazeState) -> tuple:
    return state.player, state.pellets, state.walls, state.enemies


class MazeStateTests(unittest.TestCase):
    def test_compat_properties_and_neighbors(self):
        s = MazeState(5, 4, (0, 0))
        self.assertEqual(s.snake, ((0, 0),))
        self.assertEqual(s.confidence, 1.0)
        self.assertEqual(s.direction, Direction.RIGHT)
        self.assertIsNone(s.neighbor((0, 0), Direction.LEFT))
        self.assertIsNone(s.neighbor((4, 3), Direction.DOWN))
        self.assertEqual(s.neighbor((0, 0), Direction.DOWN), (0, 1))
        w = MazeState(5, 4, (0, 0), wrap=True)
        self.assertEqual(w.neighbor((0, 0), Direction.LEFT), (4, 0))
        self.assertEqual(w.neighbor((2, 3), Direction.DOWN), (2, 0))


class PlannerTests(unittest.TestCase):
    def test_routes_around_wall_to_pellet(self):
        s = board("""
#######
#P#  .#
# # # #
#   # #
#######
""")
        plan = choose_maze_move(s)
        self.assertEqual(plan.direction, Direction.DOWN)
        self.assertEqual(plan.path[-1], (5, 1))
        self.assertEqual(len(plan.path), 8)  # shortest route around both walls
        for a, b in zip(plan.path, plan.path[1:]):
            self.assertEqual(abs(a[0] - b[0]) + abs(a[1] - b[1]), 1)
            self.assertNotIn(b, s.walls)

    def test_picks_nearest_pellet_even_if_reversing(self):
        s = board("""
#########
#.P    .#
#########
""", direction=Direction.RIGHT)
        plan = choose_maze_move(s)
        self.assertEqual(plan.direction, Direction.LEFT)
        self.assertEqual(plan.path, ((1, 1),))

    def test_wraps_through_tunnel(self):
        s = board("""
#####
P   .
#####
""", wrap=True)
        plan = choose_maze_move(s)
        self.assertEqual(plan.direction, Direction.LEFT)
        self.assertEqual(plan.path, ((4, 1),))

    def test_never_moves_into_enemy_even_for_pellet(self):
        s = board("""
#######
#  PE.#
## ####
#.    #
#######
""")
        plan = choose_maze_move(s)
        self.assertNotEqual(plan.direction, Direction.RIGHT)
        self.assertIsNotNone(plan.direction)

    def test_avoids_cell_enemy_reaches_next_tick(self):
        # The pellet next to the player is also next to the enemy: stepping
        # there could meet the enemy, so the planner goes for the far pellet.
        s = board("""
#########
#.   P.E#
#### ####
#       #
#########
""")
        plan = choose_maze_move(s)
        self.assertNotEqual(plan.direction, Direction.RIGHT)
        self.assertIn(plan.direction, (Direction.LEFT, Direction.DOWN))

    def test_moving_enemy_makes_dead_end_pellet_a_trap(self):
        text = """
#############
#.#         #
# # ####### #
# # #     # #
# # # ### # #
# P         #
# ######### #
#         . #
#############
"""
        free = board(text)
        # Without enemies the closer pellet, at the end of the left pocket, wins.
        plan = choose_maze_move(free)
        self.assertEqual((plan.direction, plan.path[-1]), (Direction.LEFT, (1, 1)))
        # An enemy two cells below the pocket mouth never touches the route,
        # and the player could even reach the pellet first, but the enemy can
        # seal the mouth while the player is inside. The planner predicts that
        # and takes the far pellet round the loop instead.
        threatened = board(text.replace("#         . #", "#E        . #"))
        enemy_dist = _bfs(threatened, threatened.enemies)
        arrive, _ = _race(threatened, (1, 5), 1, enemy_dist, REACH_CAP)
        self.assertIn((1, 1), arrive)  # reachable in time...
        plan = choose_maze_move(threatened)  # ...but rejected: no way out after eating
        self.assertEqual(plan.direction, Direction.RIGHT)
        self.assertEqual(plan.path[-1], (10, 7))
        self.assertNotIn((1, 5), plan.path)

    def test_flees_when_no_pellet_is_safe(self):
        s = board("""
###########
#         #
# ####### #
#.E P     #
# ####### #
#         #
###########
""")
        plan = choose_maze_move(s)
        self.assertEqual(plan.direction, Direction.RIGHT)  # away from the enemy
        self.assertTrue(plan.reason.startswith("flee"), plan.reason)

    def test_keeps_moving_when_cornered_but_a_move_is_safe(self):
        s = board("""
#########
#P   ####
#### ####
#  E    #
#########
""")
        # The enemy can block the pocket exit; stepping right is still legal
        # this tick, so the planner keeps moving instead of freezing.
        plan = choose_maze_move(s)
        self.assertEqual(plan.direction, Direction.RIGHT)
        self.assertTrue(plan.reason.startswith("cornered"), plan.reason)

    def test_fails_closed_when_trapped(self):
        pinched = board("""
#######
#E P E#
#######
""")
        plan = choose_maze_move(pinched)
        self.assertIsNone(plan.direction)
        self.assertIn("trapped", plan.reason)
        walled = board("""
###
#P#
###
""")
        self.assertIsNone(choose_maze_move(walled).direction)

    def test_caught_state_returns_none(self):
        s = MazeState(5, 5, (2, 2), enemies=frozenset({(2, 2)}))
        self.assertIsNone(choose_maze_move(s).direction)

    def test_wanders_without_pellets_instead_of_freezing(self):
        s = board("""
#####
# P #
#####
""")
        plan = choose_maze_move(s)
        self.assertIn(plan.direction, (Direction.LEFT, Direction.RIGHT))


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.game = MazeGame(seed=3)
        for d in (Direction.RIGHT,) * 3 + (Direction.DOWN,) * 2:
            self.game.step(d)
        self.assertTrue(self.game.alive)

    def observe(self, rgb, vision=None) -> MazeObservation:
        return (vision or MazeVision()).observe(rgb, timestamp=5.0)

    def test_clean_frames_at_several_scales(self):
        for cs in (6, 9, 13, 24, 31):
            obs = self.observe(self.game.frame(cs))
            self.assertIsNotNone(obs.state, (cs, obs.reason))
            self.assertEqual(seen(obs.state), visible(self.game), cs)
            self.assertEqual(obs.state.timestamp, 5.0)
            self.assertEqual((obs.state.width, obs.state.height), (20, 20))

    def test_resampled_non_integer_scales(self):
        base = Image.fromarray(self.game.frame(24))
        for size, method in (((437, 389), Image.Resampling.BILINEAR),
                             ((301, 333), Image.Resampling.BICUBIC),
                             ((260, 260), Image.Resampling.LANCZOS),
                             ((517, 503), Image.Resampling.NEAREST)):
            obs = self.observe(np.asarray(base.resize(size, method)))
            self.assertIsNotNone(obs.state, (size, obs.reason))
            self.assertEqual(seen(obs.state), visible(self.game), size)

    def test_noise_and_grid_lines(self):
        rng = np.random.default_rng(7)
        frame = self.game.frame(20).astype(np.float64)
        noisy = np.clip(frame + rng.normal(0, 14, frame.shape), 0, 255).astype(np.uint8)
        salt = noisy.copy()
        mask = rng.random(salt.shape[:2]) < 0.05
        salt[mask] = rng.integers(0, 256, (int(mask.sum()), 3))
        lined = self.game.frame(20)
        lined[::20, :] = (120, 120, 120)
        lined[:, ::20] = (120, 120, 120)
        for name, img in (("gaussian", noisy), ("salt", salt), ("grid", lined)):
            obs = self.observe(img)
            self.assertIsNotNone(obs.state, (name, obs.reason))
            self.assertEqual(seen(obs.state), visible(self.game), name)

    def test_rgba_and_unit_float_input(self):
        frame = self.game.frame(12)
        rgba = np.dstack([frame, np.full(frame.shape[:2], 255, np.uint8)])
        self.assertEqual(seen(self.observe(rgba).state), visible(self.game))
        self.assertEqual(seen(self.observe(frame / 255.0).state), visible(self.game))

    def test_pellet_smaller_than_cell(self):
        cs = 24
        frame = self.game.frame(cs)
        x, y = sorted(set(self.game.pellets) - set(self.game.enemies))[0]
        cell = frame[y * cs:(y + 1) * cs, x * cs:(x + 1) * cs]
        food = np.all(cell == MAZE_PALETTE["food"], axis=2).sum()
        self.assertGreater(food, 0)
        self.assertLess(food, cs * cs / 4)

    def test_rejects_unknown_colour(self):
        frame = self.game.frame(16)
        frame[16 * 5:16 * 6, 16 * 9:16 * 10] = (0, 255, 0)
        obs = self.observe(frame)
        self.assertIsNone(obs.state)
        self.assertIn("unknown", obs.reason)
        self.assertIn("(9,5)", obs.reason)

    def test_rejects_ambiguous_colour(self):
        frame = self.game.frame(16)
        mid = (np.array(MAZE_PALETTE["food"]) + np.array(DEFAULT_ENEMY)) // 2
        frame[16 * 7:16 * 8, 16 * 2:16 * 3] = mid
        obs = self.observe(frame)
        self.assertIsNone(obs.state)
        self.assertIn("ambiguous", obs.reason)

    def test_rejects_missing_or_duplicate_player(self):
        hidden = dict(MAZE_PALETTE, head=MAZE_PALETTE["background"])
        obs = self.observe(self.game.frame(16, palette=hidden))
        self.assertIsNone(obs.state)
        self.assertEqual(obs.reason, "player not found")
        frame = self.game.frame(16)
        x, y = self.game.player
        frame[16 * 18:16 * 19, 16 * 18:16 * 19] = frame[y * 16:(y + 1) * 16, x * 16:(x + 1) * 16]
        obs = self.observe(frame)
        self.assertIsNone(obs.state)
        self.assertIn("ambiguous player", obs.reason)

    def test_rejects_invalid_frames(self):
        for bad in (np.zeros((40, 40), np.uint8), np.zeros((10, 10, 3), np.uint8)):
            obs = self.observe(bad)
            self.assertIsNone(obs.state)
            self.assertIn("invalid frame", obs.reason)

    def test_direction_inferred_from_movement_and_reset(self):
        game = MazeGame(seed=3)
        vision = MazeVision()
        self.assertEqual(vision.observe(game.frame(10)).state.direction, Direction.RIGHT)
        game.step(Direction.RIGHT)
        game.step(Direction.LEFT)  # reverse
        self.assertEqual(game.direction, Direction.LEFT)
        self.assertEqual(vision.observe(game.frame(10)).state.direction, Direction.RIGHT)
        # No movement between frames keeps the last direction; a real move updates it.
        game2 = MazeGame(seed=3)
        v2 = MazeVision()
        v2.observe(game2.frame(10))
        game2.step(Direction.RIGHT)
        self.assertEqual(v2.observe(game2.frame(10)).state.direction, Direction.RIGHT)
        before = game2.player
        game2.step(Direction.LEFT)
        self.assertEqual(game2.player[0], before[0] - 1)
        self.assertEqual(v2.observe(game2.frame(10)).state.direction, Direction.LEFT)
        self.assertEqual(v2.observe(game2.frame(10)).state.direction, Direction.LEFT)
        v2.reset()
        self.assertEqual(v2.observe(game2.frame(10)).state.direction, Direction.RIGHT)

    def test_direction_across_wrap_edge(self):
        palette = MAZE_PALETTE
        def frame(px):
            img = np.zeros((40, 40, 3), np.uint8)
            img[:] = palette["background"]
            img[0:10, px * 10:(px + 1) * 10] = palette["head"]
            return img
        vision = MazeVision(MazeVisionConfig(cols=4, rows=4, wrap=True))
        vision.observe(frame(0))
        state = vision.observe(frame(3)).state
        self.assertEqual(state.direction, Direction.LEFT)
        self.assertTrue(state.wrap)

    def test_duck_typed_config_with_hex_and_default_enemy(self):
        cfg = SimpleNamespace(cols=20, rows=20, tolerance=60.0, wrap=False, palette={
            "head": "#fff3bf", "body": "#42d4c6", "food": "#ff6688",
            "wall": [[89, 100, 120], [95, 105, 125]], "background": "#17212f"})
        obs = MazeVision(cfg).observe(self.game.frame(16))
        self.assertIsNotNone(obs.state, obs.reason)
        self.assertEqual(seen(obs.state), visible(self.game))
        with self.assertRaises(ValueError):
            MazeVision(SimpleNamespace(cols=20, rows=20, tolerance=60.0, wrap=False, palette={"head": "#ffffff"}))


class GameTests(unittest.TestCase):
    def test_deterministic_per_seed(self):
        a, b, c = MazeGame(seed=5), MazeGame(seed=5), MazeGame(seed=6)
        self.assertTrue(np.array_equal(a.frame(8), b.frame(8)))
        self.assertNotEqual(a.walls, c.walls)
        moves = [Direction.RIGHT, Direction.DOWN, None, Direction.LEFT, Direction.UP] * 6
        for m in moves:
            a.step(m)
            b.step(m)
        self.assertEqual(visible(a), visible(b))
        self.assertEqual((a.score, a.steps, a.alive), (b.score, b.steps, b.alive))
        a.reset()
        self.assertTrue(np.array_equal(a.frame(8), MazeGame(seed=5).frame(8)))
        self.assertEqual((a.score, a.steps, a.alive), (0, 0, True))

    def test_layout_connected_full_of_pellets_and_safe_start(self):
        for seed in range(1, 8):
            g = MazeGame(seed=seed)
            s = g.state()
            open_cells = {(x, y) for x in range(g.cols) for y in range(g.rows)} - g.walls
            seen_cells, todo = {g.player}, [g.player]
            dist = {g.player: 0}
            while todo:
                cur = todo.pop(0)
                for d in Direction:
                    n = s.neighbor(cur, d)
                    if n is not None and n in open_cells and n not in seen_cells:
                        seen_cells.add(n)
                        dist[n] = dist[cur] + 1
                        todo.append(n)
            self.assertEqual(seen_cells, open_cells, seed)
            self.assertEqual(g.pellets, open_cells - {g.player})
            self.assertGreater(len(g.pellets), 120)
            self.assertEqual(len(g.enemies), 3)
            self.assertGreaterEqual(min(dist[e] for e in g.enemies), 6)
            border = {(x, y) for x in range(g.cols) for y in range(g.rows)
                      if x in (0, g.cols - 1) or y in (0, g.rows - 1)}
            self.assertTrue(border <= g.walls)  # closed border, no wrap
            self.assertIsNotNone(choose_maze_move(s).direction)

    def test_enemies_move_and_walls_block(self):
        g = MazeGame(seed=2)
        start = list(g.enemies)
        g.direction = Direction.LEFT
        g.step(Direction.UP)  # requested and current directions both hit the border
        self.assertEqual(g.player, (1, 1))
        self.assertTrue(g.alive)
        self.assertEqual(g.steps, 1)
        self.assertNotEqual(g.enemies, start)
        # A blocked turn request keeps the current heading (buffered turn).
        g2 = MazeGame(seed=2)
        right = g2.state().neighbor(g2.player, Direction.RIGHT)
        self.assertNotIn(right, g2.walls)
        g2.step(Direction.UP)
        self.assertEqual((g2.player, g2.direction), (right, Direction.RIGHT))

    def test_collision_ends_game(self):
        g = MazeGame(seed=2)
        nxt = next(n for d in Direction if (n := g.state().neighbor(g.player, d)) not in g.walls)
        g.enemies[0] = nxt
        d = next(d for d in Direction if g.state().neighbor(g.player, d) == nxt)
        self.assertFalse(g.step(d))
        self.assertFalse(g.alive)
        self.assertFalse(g.step(Direction.RIGHT))

    def test_frame_palette(self):
        from arena_bot.lab import PALETTE as LAB
        for key in ("head", "body", "food", "wall", "background"):
            self.assertEqual(list(MAZE_PALETTE[key]), list(LAB[key]), key)
        self.assertEqual(tuple(MAZE_PALETTE["enemy"]), DEFAULT_ENEMY)
        frame = MazeGame(seed=1).frame(24)
        self.assertEqual(frame.shape, (480, 480, 3))
        self.assertEqual(frame.dtype, np.uint8)
        colors = {tuple(c) for c in frame.reshape(-1, 3)}
        expected = {tuple(MAZE_PALETTE[k]) for k in ("head", "food", "wall", "background", "enemy")}
        self.assertTrue(expected <= colors)


class EndToEndTests(unittest.TestCase):
    def play(self, seed: int, cell_size: int, limit: int = 1500):
        game, vision = MazeGame(seed=seed), MazeVision()
        failures = 0
        while game.alive and not game.won and game.steps < limit:
            obs = vision.observe(game.frame(cell_size))
            if obs.state is None:
                failures += 1
                break
            self.assertEqual(seen(obs.state), visible(game))
            game.step(choose_maze_move(obs.state).direction)
        return game, failures

    def test_rendered_play_clears_default_board(self):
        game, failures = self.play(seed=1, cell_size=12)
        self.assertEqual(failures, 0)
        self.assertTrue(game.alive)
        self.assertTrue(game.won, f"score {game.score}, {len(game.pellets)} pellets left")
        self.assertFalse(game.step(Direction.LEFT))  # finished games do not advance

    def test_rendered_play_scores_on_other_boards(self):
        # Not every board is cleared (enemies can pinch the player); require
        # solid progress on average instead of claiming the bot is unbeatable.
        scores, cleared = [], 0
        for seed in (3, 4, 6, 7):
            game, failures = self.play(seed=seed, cell_size=9)
            self.assertEqual(failures, 0)
            scores.append(game.score)
            cleared += game.won
        self.assertGreaterEqual(cleared, 2, scores)
        self.assertGreater(sum(scores) / len(scores), 100, scores)


if __name__ == "__main__":
    unittest.main()
