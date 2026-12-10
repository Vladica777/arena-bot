"""Snake v8: levels in a row.

Level 1 ends when its timer runs out with the snake alive; the game then shows "Nivelul N" for about 3 s and
starts the next level by itself (no button). From level 2 on, the board carries barriers: dark grey bars of
3-4 cells. Before v8 every level-2 frame was rejected as an overlay (one blob bigger than 2.5 cells), so the
bot never resumed and the snake ran straight into a wall or the bar.

Synthetic boards use the sprite templates in ``arena_bot/templates``. Tests on real recorded shots use
``tests/fixtures_local/levels``. Both are game art, kept out of the public repository; the tests that need
them skip without them.
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("ARENA_FLOW_TIMING_STORE", "0")

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from arena_bot import flow_rec, flow_timing  # noqa: E402
from arena_bot.controller import Controller  # noqa: E402
from arena_bot.flow_facts import analyse  # noqa: E402
from arena_bot.flow_timing import FlowTiming, FlowTimingStore  # noqa: E402
from arena_bot.iqos_flow import (CALIBRATED_BACKGROUND, FlowError, IQOSFlowConfig, IQOSFlowTracker,  # noqa: E402
                                 recognize)
from arena_bot.model import Direction  # noqa: E402
from arena_bot.runtime import ContinuousController  # noqa: E402
from arena_bot.vision import VisionConfig  # noqa: E402

D = Direction
BG = CALIBRATED_BACKGROUND
INNER = (3, 3, 907, 603)
PX, PY = 904 / 21, 600 / 14
TEMPLATES = HERE.parent / "arena_bot" / "templates"
LOCAL = HERE / "fixtures_local" / "levels"
BAR_RGB = (61, 62, 66)          # barrier tile colour measured on the level-2 shots


HAVE_TEMPLATES = (TEMPLATES / "iqos_flow_head_right.png").is_file() and (TEMPLATES / "iqos_flow_ring_up.png").is_file()
NEEDS_TEMPLATES = unittest.skipUnless(HAVE_TEMPLATES, "sprite templates (arena_bot/templates) not present")


def _tpl(name):
    with Image.open(TEMPLATES / name) as im:
        return np.asarray(im.convert("RGBA"))


HEAD = _tpl("iqos_flow_head_right.png") if HAVE_TEMPLATES else None
RING = _tpl("iqos_flow_ring_up.png") if HAVE_TEMPLATES else None
HEAD_ROT = {D.RIGHT: 0, D.UP: 1, D.LEFT: 2, D.DOWN: 3}
RING_ROT = {D.UP: 0, D.LEFT: 1, D.DOWN: 2, D.RIGHT: 3}


def cell_box(c, inset=2):
    return (INNER[0] + c[0] * PX + inset, INNER[1] + c[1] * PY + inset,
            INNER[0] + (c[0] + 1) * PX - inset, INNER[1] + (c[1] + 1) * PY - inset)


def render(snake, direction, food=(), bars=(), blobs=()):
    """2x capture of the board. ``bars``: lists of cells drawn as one rounded grey run each;
    ``blobs``: (cells, rgb) filled rectangles (items, overlays)."""
    img = Image.new("RGB", (912, 608), (62, 61, 75))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, 910, 606), radius=21, fill=(148, 209, 154))
    d.rounded_rectangle((3, 3, 906, 602), radius=18, fill=BG)
    for run in bars:
        x0 = min(cell_box(c)[0] for c in run)
        y0 = min(cell_box(c)[1] for c in run)
        x1 = max(cell_box(c)[2] for c in run)
        y1 = max(cell_box(c)[3] for c in run)
        d.rounded_rectangle((x0, y0, x1, y1), radius=int(PX * 0.4), fill=BAR_RGB)
    for cells, rgb in blobs:
        x0 = min(cell_box(c, 6)[0] for c in cells)
        y0 = min(cell_box(c, 6)[1] for c in cells)
        x1 = max(cell_box(c, 6)[2] for c in cells)
        y1 = max(cell_box(c, 6)[3] for c in cells)
        d.rectangle((x0, y0, x1, y1), fill=rgb)
    arr = np.asarray(img).copy()

    def paste(sprite, uv, k):
        s = np.rot90(sprite, k)
        cx, cy = INNER[0] + (uv[0] + 0.5) * PX, INNER[1] + (uv[1] + 0.5) * PY
        x0, y0 = int(round(cx - s.shape[1] / 2)), int(round(cy - s.shape[0] / 2))
        region = arr[y0:y0 + s.shape[0], x0:x0 + s.shape[1]]
        s = s[:region.shape[0], :region.shape[1]]
        m = s[..., 3] > 0
        region[m] = s[..., :3][m]

    for f in food:
        paste(RING, f, 0)
    for seg in reversed(snake[1:]):
        paste(RING, seg, RING_ROT[direction])
    paste(HEAD, snake[0], HEAD_ROT[direction])
    return arr


VBAR = [(10, 4), (10, 5), (10, 6)]           # live 210530: the bar in front of the start cell
HBAR = [(15, 10), (16, 10), (17, 10), (18, 10)]   # live 205019


@NEEDS_TEMPLATES
class BarrierRecognitionTests(unittest.TestCase):
    def test_bars_are_walls_not_an_overlay(self):
        frame = render([(5, 6), (4, 6), (3, 6)], D.RIGHT, food=[(14, 3)], bars=[VBAR, HBAR])
        det = recognize(frame)
        self.assertEqual(sorted(det.barriers), sorted(VBAR + HBAR))
        self.assertTrue(set(VBAR + HBAR) <= set(det.obstacles))
        self.assertEqual(det.snake[0], (5, 6))
        self.assertEqual(det.food, ((14, 3),))
        with self.assertRaises(FlowError) as cm:
            recognize(frame, IQOSFlowConfig(barrier_walls=False))
        self.assertEqual(cm.exception.reason, "overlay_or_unknown_large")

    def test_only_the_bar_cells_are_blocked(self):
        det = recognize(render([(5, 6), (4, 6)], D.RIGHT, food=[(14, 3)], bars=[HBAR]))
        self.assertFalse({(15, 9), (15, 11), (14, 10), (19, 10)} & set(det.obstacles))

    def test_item_next_to_a_bar_stays_a_separate_sprite(self):
        item = ([(10, 7)], (230, 120, 40))         # orange item touching the bar's lower end
        det = recognize(render([(5, 6), (4, 6)], D.RIGHT, food=[(14, 3)], bars=[VBAR], blobs=[item]))
        self.assertEqual(sorted(det.barriers), sorted(VBAR))
        self.assertIn((10, 7), det.obstacles)

    def test_dark_square_and_bright_blobs_stay_overlays(self):
        square = ([(x, y) for x in range(8, 11) for y in range(4, 7)], BAR_RGB)    # banner's dark centre
        orange = ([(x, y) for x in range(8, 11) for y in range(4, 7)], (230, 120, 40))
        for blob in (square, orange):
            with self.assertRaises(FlowError) as cm:
                recognize(render([(5, 6), (4, 6)], D.RIGHT, food=[(14, 3)], blobs=[blob]))
            self.assertEqual(cm.exception.reason, "overlay_or_unknown_large")


def level2_frames(t0=0.0, tick=0.18, fps=0.06, start=(5, 6), until_x=9):
    """Level-2 start as recorded: a head alone at (5, 6) running right toward a bar at x=10."""
    out = []
    t = t0
    x = start[0]
    while x <= until_x:
        out.append((t, render([(x, start[1])], D.RIGHT, food=[(14, 3)], bars=[VBAR])))
        t += fps
        if t - t0 >= (x - start[0] + 1) * tick:
            x += 1
    return out


@NEEDS_TEMPLATES
class LevelTwoRuntimeTests(unittest.TestCase):
    """The runtime resumes on a level-2 board and never plans into the bar."""

    def run_level(self, cfg):
        def factory():
            return Controller(VisionConfig(), kind="flow", tracker=IQOSFlowTracker(cfg), input_delay_ms=0,
                              max_missed_steps=2)
        cc = ContinuousController(factory)
        cc.suspend("overlay_or_unknown_large", now=-1.0)
        plans = []
        for t, frame in level2_frames():
            d = cc.process(frame, now=t)
            if d.plan is not None and not d.reason.startswith("Waiting"):
                plans.append(d)
        return cc, plans

    def test_resumes_and_avoids_the_bar(self):
        cc, plans = self.run_level(IQOSFlowConfig())
        self.assertTrue(plans, "never resumed on the level-2 board")
        self.assertTrue(set(VBAR) <= set(cc.active.state.obstacles))
        for d in plans:
            self.assertFalse(set(d.plan.path) & set(VBAR), d.reason)
        self.assertIn(plans[-1].plan.direction, (D.UP, D.DOWN))      # turned off row 6 before the bar

    def test_without_barrier_walls_it_never_resumes(self):
        _cc, plans = self.run_level(IQOSFlowConfig(barrier_walls=False))
        self.assertEqual(plans, [])


class LevelTimingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = FlowTimingStore(Path(self.tmp.name) / "t.json")

    def tearDown(self):
        FlowTiming.LEVEL_RESEED = True
        self.tmp.cleanup()

    def learned_l1(self):
        tm = FlowTiming(store=self.store)
        tm.set_board(21, 14, 1)
        tm._tick = 186.0                     # learned on level 1
        return tm

    def test_new_level_starts_from_its_default_seed(self):
        tm = self.learned_l1()
        tm.set_board(21, 14, 2)
        self.assertEqual(tm.board_key, "21x14:L2")
        self.assertAlmostEqual(tm.tick_ms, flow_timing.LEVEL_SEED_TICK_MS[2])
        self.assertEqual(tm.level_changes, 1)

    def test_new_level_uses_its_stored_row(self):
        self.store.save("21x14:L2", {"tick_ms": 176.0, "latency_ms": 100.0})
        tm = self.learned_l1()
        tm.set_board(21, 14, 2)
        self.assertAlmostEqual(tm.tick_ms, 176.0)
        self.assertAlmostEqual(tm.seed_latency_ms, 100.0)

    def test_switch_off_keeps_the_level_1_tick(self):
        FlowTiming.LEVEL_RESEED = False
        tm = self.learned_l1()
        tm.set_board(21, 14, 2)
        self.assertAlmostEqual(tm.tick_ms, 186.0)

    def test_same_level_again_keeps_the_learned_tick(self):
        tm = self.learned_l1()
        tm.set_board(21, 14, 1)
        tm.set_board(21, 14, None)
        self.assertAlmostEqual(tm.tick_ms, 186.0)


class _Rec:
    def __init__(self):
        self.events = []

    def event(self, ev, **kw):
        self.events.append(dict(kw, ev=ev))


class _Det:
    def __init__(self, barriers):
        self.barriers = barriers


class _Ctl:
    def __init__(self, level, barriers):
        self.level = level
        self.flow_hud_hint = {"level": level, "score": 350, "time_left": 58}
        self.timing = FlowTiming(use_store=False)
        self.tracker = type("T", (), {"last_detection": _Det(barriers)})()

    def _flow_level(self):
        return self.level


class LevelEventTests(unittest.TestCase):
    def tearDown(self):
        flow_rec.LEVEL_EVENTS = True

    def feed(self, seq):
        rec = _Rec()
        fr = flow_rec.FlowRecorder(rec)
        for level, bars in seq:
            ctl = _Ctl(level, bars)
            fr._level_events(ctl, ctl.tracker.last_detection, {}, ((5, 6),))
        return rec.events

    def test_level_change_and_barriers_are_logged(self):
        ev = self.feed([(1, ()), (1, ()), (2, tuple(VBAR)), (2, tuple(VBAR))])
        lc = [e for e in ev if e["ev"] == "level_change"]
        self.assertEqual(len(lc), 1)
        self.assertEqual((lc[0]["frm"], lc[0]["to"]), (1, 2))
        self.assertEqual(lc[0]["barriers"], [list(c) for c in VBAR])
        self.assertEqual([e["cells"] for e in ev if e["ev"] == "barriers"], [[list(c) for c in VBAR]])

    def test_switch_off_logs_nothing(self):
        flow_rec.LEVEL_EVENTS = False
        self.assertEqual(self.feed([(1, ()), (2, tuple(VBAR))]), [])

    def test_flow_facts_counts_levels(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "g"
            d.mkdir()
            rows = [{"ev": "hud", "t": 1.0, "level": 1}, {"ev": "level_change", "t": 61.0, "frm": 1, "to": 2,
                                                         "barriers": [list(c) for c in VBAR]},
                    {"ev": "hud", "t": 62.0, "level": 2}]
            (d / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (d / "frames.jsonl").write_text("")
            facts = {r["fact"]: r for r in analyse([d])}
            self.assertEqual(facts["level changes (from -> to: count)"]["value"], {"1->2": 1})
            self.assertEqual(facts["barrier cells per level (median)"]["value"], {"2": 3})


# --------------------------------------------------------------------------- real recorded shots (local only)

def _shot(name, scale):
    im = Image.open(LOCAL / name).convert("RGB")
    if scale > 1:
        im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    return np.asarray(im)


@unittest.skipUnless(LOCAL.is_dir(), "local level shots not present")
class RecordedLevelShotTests(unittest.TestCase):
    """Quarter-resolution JPEG shots of the live v6 level transitions (rounds 204514, 205019, 210530)."""

    def setUp(self):
        self.truth = json.loads((LOCAL / "truth.json").read_text())

    def test_level_two_bars_on_real_shots(self):
        n = 0
        for name, row in self.truth.items():
            if row["kind"] != "level2":
                continue
            for scale in (1, 4):
                frame = _shot(name, scale)
                try:
                    det = recognize(frame)
                except FlowError as exc:
                    det = exc.detection
                    self.assertNotEqual(exc.reason, "overlay_or_unknown_large", f"{name} x{scale}")
                self.assertEqual(sorted(map(tuple, row["bars"])), sorted(det.barriers), f"{name} x{scale}")
                with self.assertRaises(FlowError) as cm:
                    recognize(frame, IQOSFlowConfig(barrier_walls=False))
                self.assertEqual(cm.exception.reason, "overlay_or_unknown_large", f"{name} x{scale} (old)")
                n += 1
        self.assertGreaterEqual(n, 6)

    def test_transition_screens_are_never_a_board(self):
        n = 0
        for name, row in self.truth.items():
            if row["kind"] == "level2":
                continue
            for scale in (1, 4):
                with self.assertRaises(FlowError, msg=f"{name} x{scale}") as cm:
                    recognize(_shot(name, scale))
                if row["kind"] in ("banner", "countdown"):
                    self.assertEqual(cm.exception.reason, "overlay_or_unknown_large", name)
                n += 1
        self.assertGreaterEqual(n, 4)


if __name__ == "__main__":
    unittest.main()
