"""Tests for arena_bot.vision using synthetic Pillow-rendered boards.

These boards imitate the local fixture only; they say nothing about whether the
recognizer is calibrated for any real game.
"""
from __future__ import annotations

import unittest

import numpy as np
from PIL import Image, ImageDraw

from arena_bot.model import Direction
from arena_bot.vision import (
    LABEL_BODY, LABEL_FOOD, LABEL_HEAD, LABEL_UNKNOWN, LABEL_WALL,
    VisionConfig, VisionTracker, classify_cells, default_palette,
)

BASE = 24
GRID_LINE = (35, 48, 66)


def render(snake, *, cols=20, rows=20, food=(), walls=(), scale=1.0, size=None, noise=0.0,
           seed=0, palette=None, eyes=False, grid=True, extra=None, body_colors=None,
           draw_head=True, cell_w=BASE, cell_h=BASE):
    pal = palette or default_palette()

    def rgb(v):
        if isinstance(v, str):
            v = v.lstrip("#")
            return tuple(int(v[i:i + 2], 16) for i in (0, 2, 4))
        return tuple(int(c) for c in v)

    img = Image.new("RGB", (cols * cell_w, rows * cell_h), rgb(pal["background"]))
    d = ImageDraw.Draw(img)

    def box(c, inset):
        x, y = c
        return [x * cell_w + inset, y * cell_h + inset,
                (x + 1) * cell_w - 1 - inset, (y + 1) * cell_h - 1 - inset]

    for w in walls:
        d.rectangle(box(w, 0), fill=rgb(pal["wall"]))
    for f in food:
        d.ellipse(box(f, 3), fill=rgb(pal["food"]))
    shades = body_colors or [pal["body"]]
    for i, b in enumerate(snake[1:]):
        d.rounded_rectangle(box(b, 2), radius=4, fill=rgb(shades[i % len(shades)]))
    if snake and draw_head:
        d.rounded_rectangle(box(snake[0], 2), radius=5, fill=rgb(pal["head"]))
        if eyes:
            x, y = snake[0][0] * cell_w, snake[0][1] * cell_h
            for ex in (cell_w // 3, 2 * cell_w // 3 - 2):
                d.rectangle([x + ex, y + cell_h // 3, x + ex + 2, y + cell_h // 3 + 2], fill=(10, 10, 10))
    for c, color in (extra or {}).items():
        d.rectangle(box(c, 2), fill=rgb(color))
    if grid:
        for x in range(0, cols * cell_w + 1, cell_w):
            d.line([(x, 0), (x, rows * cell_h)], fill=GRID_LINE)
        for y in range(0, rows * cell_h + 1, cell_h):
            d.line([(0, y), (cols * cell_w, y)], fill=GRID_LINE)
    if size is None and scale != 1.0:
        size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    if size is not None:
        img = img.resize(size, Image.BILINEAR)
    arr = np.asarray(img).copy()
    if noise:
        rng = np.random.default_rng(seed)
        arr = np.clip(arr.astype(np.float64) + rng.normal(0.0, noise, arr.shape), 0, 255).astype(np.uint8)
    return arr


def serpentine_path(x0=3, x1=12, y0=4, rows=6):
    """Tight boustrophedon head path; a snake following it touches itself non-consecutively."""
    path = []
    for i in range(rows):
        xs = range(x0, x1 + 1) if i % 2 == 0 else range(x1, x0 - 1, -1)
        path.extend((x, y0 + i) for x in xs)
    return path


STRAIGHT = ((8, 10), (7, 10), (6, 10), (5, 10))
FOOD = frozenset({(14, 4)})
WALLS = frozenset({(0, 0), (1, 0), (19, 19)})


class ConfigTests(unittest.TestCase):
    def test_defaults(self):
        cfg = VisionConfig()
        self.assertEqual((cfg.cols, cfg.rows, cfg.tolerance, cfg.wrap), (20, 20, 65, False))
        self.assertEqual(cfg.palette["head"], [0xFF, 0xF3, 0xBF])
        self.assertEqual(cfg.palette["background"], [0x17, 0x21, 0x2F])
        colors, classes = cfg.palette_arrays()
        self.assertEqual(colors.shape, (5, 3))
        self.assertEqual(len(classes), 5)

    def test_validation(self):
        with self.assertRaises(ValueError):
            VisionConfig(palette={"head": [1, 2, 3], "body": [4, 5, 6]})  # no background
        with self.assertRaises(ValueError):
            VisionConfig(palette={**default_palette(), "bodyy": [1, 2, 3]})
        with self.assertRaises(ValueError):
            VisionConfig(palette={**default_palette(), "head": [300, 0, 0]})
        with self.assertRaises(ValueError):
            VisionConfig(min_agreement=0.5)
        with self.assertRaises(ValueError):
            VisionConfig(cols=1)

    def test_hex_and_multi_shade_palette(self):
        cfg = VisionConfig(palette={"head": "#fff3bf", "body": [[66, 212, 198], "#1e968c"],
                                    "background": "#17212f"})
        colors, classes = cfg.palette_arrays()
        self.assertEqual(len(colors), 4)
        self.assertEqual(sorted(classes.tolist()).count(LABEL_BODY), 2)


class StaticRecognitionTests(unittest.TestCase):
    def check_straight(self, img, cfg=None):
        obs = VisionTracker(cfg).observe(img, timestamp=0.0)
        self.assertTrue(obs.ok, obs.reason)
        self.assertEqual(obs.reason, "ok")
        st = obs.state
        self.assertEqual(st.snake, STRAIGHT)
        self.assertEqual(st.food, FOOD)
        self.assertEqual(st.obstacles, WALLS)
        self.assertEqual(st.direction, Direction.RIGHT)
        self.assertEqual((st.width, st.height), (20, 20))
        self.assertEqual(st.timestamp, 0.0)
        return obs

    def test_initial_paused_board_various_scales(self):
        for scale in (0.45, 0.5, 0.8, 1.0, 1.37, 2.0):
            with self.subTest(scale=scale):
                self.check_straight(render(STRAIGHT, food=FOOD, walls=WALLS, scale=scale))

    def test_non_integer_and_non_square_size(self):
        self.check_straight(render(STRAIGHT, food=FOOD, walls=WALLS, size=(437, 391)))

    def test_noise_and_head_details(self):
        for seed in range(3):
            with self.subTest(seed=seed):
                img = render(STRAIGHT, food=FOOD, walls=WALLS, scale=0.9, noise=15, seed=seed, eyes=True)
                self.check_straight(img)

    def test_float_and_rgba_input(self):
        img = render(STRAIGHT, food=FOOD, walls=WALLS)
        self.check_straight(img.astype(np.float32) / 255.0)
        rgba = np.concatenate([img, np.full(img.shape[:2] + (1,), 255, np.uint8)], axis=2)
        self.check_straight(rgba)

    def test_labels_layout(self):
        obs = self.check_straight(render(STRAIGHT, food=FOOD, walls=WALLS))
        self.assertEqual(obs.labels.shape, (20, 20))
        self.assertEqual(obs.labels[10, 8], LABEL_HEAD)   # [row, col]
        self.assertEqual(obs.labels[10, 5], LABEL_BODY)
        self.assertEqual(obs.labels[4, 14], LABEL_FOOD)
        self.assertEqual(obs.labels[0, 1], LABEL_WALL)

    def test_classify_cells_direct(self):
        labels, agreement = classify_cells(render(STRAIGHT), VisionConfig())
        self.assertEqual(labels[10, 8], LABEL_HEAD)
        self.assertGreaterEqual(float(agreement.min()), 0.6)

    def test_direction_from_neck(self):
        cases = {
            Direction.UP: ((5, 5), (5, 6), (5, 7)),
            Direction.DOWN: ((5, 7), (5, 6), (5, 5)),
            Direction.LEFT: ((5, 5), (6, 5), (7, 5)),
        }
        for want, snake in cases.items():
            with self.subTest(want=want):
                obs = VisionTracker().observe(render(snake), timestamp=0.0)
                self.assertTrue(obs.ok, obs.reason)
                self.assertEqual(obs.state.direction, want)

    def test_custom_grid_and_palette(self):
        pal = {"head": "#ffffff", "body": [[0, 160, 0], [0, 110, 0]], "food": "#ff0000",
               "background": "#000000"}
        snake = ((7, 3), (6, 3), (5, 3), (4, 3), (4, 4), (4, 5))
        img = render(snake, cols=12, rows=8, food={(10, 6)}, palette=pal,
                     body_colors=[[0, 160, 0], [0, 110, 0]], cell_w=30, cell_h=20, scale=0.85)
        cfg = VisionConfig(cols=12, rows=8, palette=pal, tolerance=40)
        obs = VisionTracker(cfg).observe(img, timestamp=0.0)
        self.assertTrue(obs.ok, obs.reason)
        self.assertEqual(obs.state.snake, snake)
        self.assertEqual(obs.state.food, frozenset({(10, 6)}))
        self.assertEqual((obs.state.width, obs.state.height), (12, 8))

    def test_wrap_adjacency(self):
        snake = ((0, 5), (19, 5), (18, 5))
        img = render(snake)
        obs = VisionTracker(VisionConfig(wrap=True)).observe(img, timestamp=0.0)
        self.assertTrue(obs.ok, obs.reason)
        self.assertEqual(obs.state.snake, snake)
        self.assertEqual(obs.state.direction, Direction.RIGHT)
        self.assertTrue(obs.state.wrap)
        self.assertEqual(VisionTracker().observe(img).reason, "snake_disconnected")

    def test_wrap_vertical(self):
        snake = ((4, 19), (4, 0), (4, 1))
        obs = VisionTracker(VisionConfig(wrap=True)).observe(render(snake), timestamp=0.0)
        self.assertTrue(obs.ok, obs.reason)
        self.assertEqual(obs.state.direction, Direction.UP)


class RejectionTests(unittest.TestCase):
    def test_missing_head(self):
        obs = VisionTracker().observe(render(STRAIGHT, draw_head=False))
        self.assertIsNone(obs.state)
        self.assertEqual(obs.reason, "missing_head")
        self.assertIsNotNone(obs.labels)

    def test_two_heads(self):
        img = render(STRAIGHT, extra={(4, 10): default_palette()["head"]})
        obs = VisionTracker().observe(img)
        self.assertIsNone(obs.state)
        self.assertTrue(obs.reason.startswith("ambiguous_head"), obs.reason)

    def test_disconnected_body(self):
        img = render(STRAIGHT + ((12, 15), (13, 15)))
        self.assertEqual(VisionTracker().observe(img).reason, "snake_disconnected")

    def test_branching_body(self):
        img = render(((5, 5), (4, 5), (3, 5), (6, 5)))  # body on both sides of the head
        self.assertEqual(VisionTracker().observe(img).reason, "snake_branching")

    def test_ambiguous_body_without_history(self):
        coil = ((6, 6), (5, 6), (5, 5), (6, 5))  # 2x2 block: two head-first orders
        obs = VisionTracker().observe(render(coil))
        self.assertIsNone(obs.state)
        self.assertEqual(obs.reason, "snake_ambiguous")

    def test_uncertain_cell(self):
        img = render(STRAIGHT, food=FOOD, extra={(15, 15): (200, 200, 0)})
        obs = VisionTracker().observe(img)
        self.assertIsNone(obs.state)
        self.assertEqual(obs.reason, "uncertain_cells:1")
        self.assertEqual(obs.labels[15, 15], LABEL_UNKNOWN)
        # explicitly tolerated unknown cells become obstacles, never free space
        obs = VisionTracker(VisionConfig(max_uncertain_cells=1)).observe(img)
        self.assertTrue(obs.ok, obs.reason)
        self.assertIn((15, 15), obs.state.obstacles)

    def test_heavy_noise_and_garbage(self):
        rng = np.random.default_rng(1)
        garbage = rng.integers(0, 256, (480, 480, 3), dtype=np.uint8)
        self.assertTrue(VisionTracker().observe(garbage).reason.startswith("uncertain_cells"))

    def test_invalid_images(self):
        tracker = VisionTracker()
        self.assertTrue(tracker.observe(np.zeros((100, 100), np.uint8)).reason.startswith("invalid_image"))
        self.assertTrue(tracker.observe(np.zeros((20, 20, 3), np.uint8)).reason.startswith("invalid_image"))
        self.assertTrue(tracker.observe(np.zeros((5, 5, 2), np.uint8)).reason.startswith("invalid_image"))

    def test_empty_board(self):
        self.assertEqual(VisionTracker().observe(render(())).reason, "missing_head")


class TemporalTests(unittest.TestCase):
    def test_paused_board_repeats(self):
        tracker = VisionTracker()
        img = render(STRAIGHT, food=FOOD)
        reasons = [tracker.observe(img, timestamp=0.1 * i).reason for i in range(3)]
        self.assertEqual(reasons, ["ok", "ok:tracked", "ok:tracked"])
        self.assertEqual(tracker.last_state.snake, STRAIGHT)

    def test_history_disambiguates_coil(self):
        before = ((4, 6), (4, 5), (5, 5))
        after = ((5, 6), (4, 6), (4, 5), (5, 5))  # moved right and grew: 2x2 block
        tracker = VisionTracker()
        self.assertTrue(tracker.observe(render(before), timestamp=0.0).ok)
        obs = tracker.observe(render(after), timestamp=0.1)
        self.assertEqual(obs.reason, "ok:tracked")
        self.assertEqual(obs.state.snake, after)
        self.assertEqual(obs.state.direction, Direction.RIGHT)
        tracker.reset()
        self.assertEqual(tracker.observe(render(after), timestamp=0.2).reason, "snake_ambiguous")

    def test_serpentine_tracking_touching_body(self):
        path = serpentine_path()
        length = 8
        tracker = VisionTracker()
        fresh_ok = 0
        for i in range(length - 1, len(path)):
            if i in (20, 33, 41):
                length += 1  # ate food: tail stays
            truth = tuple(reversed(path[max(0, i - length + 1):i + 1]))
            img = render(truth, food={(17, 17)}, scale=0.75, noise=8, seed=i)
            obs = tracker.observe(img, timestamp=0.05 * i)
            self.assertTrue(obs.ok, f"step {i}: {obs.reason}")
            self.assertEqual(obs.state.snake, truth, f"step {i}")
            # without history: either the unique correct answer or an explicit rejection
            fresh = VisionTracker().observe(img, timestamp=0.0)
            if fresh.ok:
                fresh_ok += 1
                self.assertEqual(fresh.state.snake, truth, f"fresh step {i}")
            else:
                self.assertIn(fresh.reason, ("snake_ambiguous", "snake_search_budget"))
        self.assertGreater(fresh_ok, 0)

    def test_length_one_direction_from_motion(self):
        tracker = VisionTracker()
        first = tracker.observe(render(((5, 5),)), timestamp=0.0)
        self.assertTrue(first.ok, first.reason)
        self.assertLessEqual(first.state.confidence, 0.5)  # direction unknown, defaulted
        second = tracker.observe(render(((5, 4),)), timestamp=0.1)
        self.assertTrue(second.ok, second.reason)
        self.assertEqual(second.state.direction, Direction.UP)
        self.assertGreater(second.state.confidence, 0.5)

    def test_missed_frame_then_recovery(self):
        path = serpentine_path()
        snake_at = lambda i: tuple(reversed(path[i - 5:i + 1]))
        tracker = VisionTracker()
        self.assertTrue(tracker.observe(render(snake_at(6)), timestamp=0.0).ok)
        self.assertEqual(tracker.observe(render(snake_at(7), draw_head=False), timestamp=0.1).reason,
                         "missing_head")
        obs = tracker.observe(render(snake_at(8)), timestamp=0.2)  # head moved 2 cells since last ok
        self.assertEqual(obs.reason, "ok:tracked")
        self.assertEqual(obs.state.snake, snake_at(8))

    def test_temporal_jump_rejected_then_confirmed(self):
        a = ((5, 10), (4, 10), (3, 10))
        b0 = ((15, 3), (14, 3), (13, 3))
        b1 = ((16, 3), (15, 3), (14, 3))
        tracker = VisionTracker()
        self.assertTrue(tracker.observe(render(a), timestamp=0.0).ok)
        jump = tracker.observe(render(b0), timestamp=0.1)
        self.assertIsNone(jump.state)
        self.assertTrue(jump.reason.startswith("temporal_jump"), jump.reason)
        self.assertEqual(tracker.last_state.snake, a)  # rejected frame did not alter history
        rec = tracker.observe(render(b1), timestamp=0.2)
        self.assertEqual(rec.reason, "ok:recovered")
        self.assertEqual(rec.state.snake, b1)
        nxt = tracker.observe(render(((17, 3), (16, 3), (15, 3))), timestamp=0.3)
        self.assertEqual(nxt.reason, "ok:tracked")

    def test_single_glitch_frame_is_ignored(self):
        a0 = ((5, 10), (4, 10), (3, 10))
        a1 = ((6, 10), (5, 10), (4, 10))
        tracker = VisionTracker()
        tracker.observe(render(a0), timestamp=0.0)
        self.assertTrue(tracker.observe(render(((15, 3), (14, 3), (13, 3))), timestamp=0.1)
                        .reason.startswith("temporal_jump"))
        obs = tracker.observe(render(a1), timestamp=0.2)
        self.assertEqual(obs.reason, "ok:tracked")
        self.assertEqual(obs.state.snake, a1)

    def test_shrink_is_treated_as_discontinuity(self):
        tracker = VisionTracker()
        tracker.observe(render(STRAIGHT), timestamp=0.0)
        obs = tracker.observe(render(STRAIGHT[:2]), timestamp=0.1)
        self.assertTrue(obs.reason.startswith("temporal_jump"), obs.reason)

    def test_stale_history_allows_fresh_detection(self):
        tracker = VisionTracker()
        tracker.observe(render(((5, 10), (4, 10), (3, 10))), timestamp=0.0)
        obs = tracker.observe(render(((15, 3), (14, 3), (13, 3))), timestamp=10.0)
        self.assertEqual(obs.reason, "ok")
        self.assertEqual(obs.state.snake[0], (15, 3))

    def test_reset_clears_history(self):
        tracker = VisionTracker()
        tracker.observe(render(((5, 10), (4, 10), (3, 10))), timestamp=0.0)
        tracker.reset()
        self.assertIsNone(tracker.last_state)
        obs = tracker.observe(render(((15, 3), (14, 3), (13, 3))), timestamp=0.1)
        self.assertEqual(obs.reason, "ok")

    def test_wrap_motion_across_edge(self):
        tracker = VisionTracker(VisionConfig(wrap=True))
        s0 = ((19, 7), (18, 7), (17, 7))
        s1 = ((0, 7), (19, 7), (18, 7))
        self.assertTrue(tracker.observe(render(s0), timestamp=0.0).ok)
        obs = tracker.observe(render(s1), timestamp=0.1)
        self.assertEqual(obs.reason, "ok:tracked")
        self.assertEqual(obs.state.snake, s1)
        self.assertEqual(obs.state.direction, Direction.RIGHT)


if __name__ == "__main__":
    unittest.main()
