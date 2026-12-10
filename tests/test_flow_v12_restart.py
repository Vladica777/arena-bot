"""Snake v12: start/retry buttons found the way Maze finds them.

1. The quick scan around the board uses the Maze capture region (30 % of the board size, at least 3 cells, per
   side) instead of the tight Snake board, so a card reaching past the board is found on the next 0.5 s poll.
2. A full-window scan accepts the Snake result card ("... nu ai completat nivelul." / "Ai finalizat nivelul 30")
   as game-over context for "Începe din nou", the role "Ai rămas fără încercări" plays on the Maze card.
Each test fails with its switch off; Maze mode is unchanged.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from arena_bot import restart, restart_vision  # noqa: E402
from arena_bot.native import Rect  # noqa: E402
from arena_bot.restart import RestartAutomation, scan_roi  # noqa: E402
from arena_bot.restart_vision import (MacTextReader, RestartButton, TextBox, button_kind,  # noqa: E402
                                      detect_game_button, find_game_button)

BG = (40, 52, 56)


class FakeReader:
    def __init__(self, boxes):
        self.boxes = list(boxes)

    def read(self, rgb):
        return list(self.boxes)


def result_card(lines=("Deși ai obținut un scor bun, nu ai completat nivelul.",), w=1600, h=1200, cx=800,
                button_y=760, label="Începe din nou"):
    """Synthetic Snake result card: the message line(s) above a light "Începe din nou" pill."""
    img = np.empty((h, w, 3), np.uint8)
    img[:] = BG
    th, tw = 32, 260
    pw, ph = tw + 2 * th, int(th * 2.4)
    px, py = cx - pw // 2, button_y - ph // 2
    r = ph // 2
    fill = (244, 244, 246)
    cv2.rectangle(img, (px + r, py), (px + pw - 1 - r, py + ph - 1), fill, cv2.FILLED)
    for x in (px + r, px + pw - 1 - r):
        cv2.circle(img, (x, py + r), r, fill, cv2.FILLED)
    cv2.putText(img, "Incepe din nou", (cx - tw // 2, button_y + th // 2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 1.05,
                (28, 28, 32), 3, cv2.LINE_AA)
    boxes = [TextBox(label, (cx - tw / 2, button_y - th / 2, tw, th), 0.95)]
    for i, line in enumerate(lines):
        boxes.append(TextBox(line, (cx - 380, button_y - 260 + i * 50, 760, 36), 1.0))
    return img, boxes, (px, py, pw, ph)


class SnakeResultContextTests(unittest.TestCase):
    def setUp(self):
        self._saved = restart_vision.SNAKE_RESULT_CONTEXT

    def tearDown(self):
        restart_vision.SNAKE_RESULT_CONTEXT = self._saved

    def test_result_card_found_by_a_full_window_scan(self):
        for lines in (("Deși ai obținut un scor bun, nu ai completat nivelul.",),
                      ("Deși ai obținut un scor bun,", "nu ai completat nivelul."),
                      ("Ai finalizat nivelul 30, ultimul nivel",),
                      ("DEȘI AI OBȚINUT UN SCOR BUN, NU AI COMPLETAT NIVELUL",)):
            img, boxes, pill = result_card(lines)
            b = find_game_button(img, reader=FakeReader(boxes), require_context=True, game="flow")
            self.assertIsNotNone(b, (lines, detect_game_button(img, reader=FakeReader(boxes), game="flow")))
            self.assertEqual(button_kind(b), "restart")
            for g, w in zip(b.rect, pill):
                self.assertLessEqual(abs(g - w), 3)

    def test_switch_off_and_maze_mode_need_the_maze_heading(self):
        img, boxes, _ = result_card()
        self.assertIsNone(find_game_button(img, reader=FakeReader(boxes), require_context=True, game="maze"))
        self.assertIsNone(find_game_button(img, reader=FakeReader(boxes), require_context=True))
        restart_vision.SNAKE_RESULT_CONTEXT = False
        self.assertIsNone(find_game_button(img, reader=FakeReader(boxes), require_context=True, game="flow"))

    def test_maze_card_still_found_in_both_modes(self):
        img, boxes, _ = result_card(("Ai rămas fără încercări",))
        for game in (None, "maze", "flow"):
            self.assertIsNotNone(find_game_button(img, reader=FakeReader(boxes), require_context=True, game=game))

    def test_other_text_is_not_context(self):
        for lines in (("nivelul 3",), ("ai completat",), ("Nu ai completat profilul",), ("Clasament",)):
            img, boxes, _ = result_card(lines)
            self.assertIsNone(find_game_button(img, reader=FakeReader(boxes), require_context=True, game="flow"),
                              lines)

    def test_message_below_the_button_is_not_context(self):
        img, boxes, _ = result_card()
        boxes[1] = TextBox(boxes[1].text, (400, 900, 760, 36), 1.0)
        self.assertIsNone(find_game_button(img, reader=FakeReader(boxes), require_context=True, game="flow"))


class ScanIO:
    """One display; the button sits at a fixed global point; every capture is recorded."""

    def __init__(self, point):
        self.point = point
        self.captures = []
        self.clicks = []

    def displays(self):
        return [Rect(0, 0, 1440, 900)]

    def capture(self, bounds, native=False):
        self.captures.append(tuple(bounds))
        return np.zeros((bounds[3] * 2, bounds[2] * 2, 3), np.uint8)

    def frontmost(self):
        return True

    def emergency_pressed(self):
        return False

    def release_all(self):
        pass

    def click(self, x, y):
        self.clicks.append((x, y))
        return True


class QuickScanRegionTests(unittest.TestCase):
    BOARD = (400, 200, 420, 280)        # a tight 21x14 Snake board (20 points per cell)

    def setUp(self):
        self._saved = restart.SNAKE_MAZE_SCAN

    def tearDown(self):
        restart.SNAKE_MAZE_SCAN = self._saved

    def detector(self, io, require_context_seen):
        def find(frame, reader=None, require_context=False, **kw):
            require_context_seen.append(require_context)
            if require_context:
                return None                   # isolate the quick scan (the full-window scan is tested above)
            x, y, w, h = io.captures[-1]
            gx, gy = io.point
            if not (x < gx < x + w and y < gy < y + h):
                return None
            sx, sy = frame.shape[1] / w, frame.shape[0] / h
            cx, cy = (gx - x) * sx, (gy - y) * sy
            return RestartButton((int(cx - 80), int(cy - 20), 160, 40), "Începe din nou", 0.95)
        return find

    def run_scan(self, game, point):
        io = ScanIO(point)
        seen = []
        a = RestartAutomation(reader=object(), detector=self.detector(io, seen), poll_seconds=.3, game=game)
        bot = NS(state=None, recovering=True, invalidate_view=Mock(), new_round=Mock(), request_fresh_plan=Mock())
        out = [a.tick(io, bot, self.BOARD, now=t) for t in (0.0, 0.35, 0.7)]
        return io, seen, out

    def test_card_past_the_board_found_by_the_quick_scan(self):
        point = (610, 200 + 280 + 110)        # 110 points below the board: past the old +70 margin
        io, seen, out = self.run_scan("flow", point)
        self.assertEqual(len(io.clicks), 1, [u.message for u in out])
        self.assertAlmostEqual(io.clicks[0][0], point[0], delta=2)
        self.assertAlmostEqual(io.clicks[0][1], point[1], delta=2)
        self.assertNotIn(True, seen)          # never needed the full-window scan
        restart.SNAKE_MAZE_SCAN = False
        io, seen, out = self.run_scan("flow", point)
        self.assertEqual(io.clicks, [])

    def test_region_is_the_maze_rule(self):
        from arena_bot.adapters import maze_capture_roi
        disp = (0, 0, 1440, 900)
        self.assertEqual(scan_roi(self.BOARD, disp, "flow"), tuple(maze_capture_roi(self.BOARD, disp, cols=21)))
        self.assertEqual(scan_roi(self.BOARD, disp, "maze"), self.BOARD)
        self.assertEqual(scan_roi(self.BOARD, disp, None), self.BOARD)

    def test_maze_quick_scan_bounds_unchanged(self):
        io, _seen, _out = self.run_scan("maze", (610, 340))
        x, y, w, h = self.BOARD
        self.assertEqual(io.captures[0], (x - 20, y - 35, w + 40, h + 105))


_FONTS = ("/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
          r"C:\Windows\Fonts\arial.ttf",
          "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf",
          "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")


def _font():
    for p in _FONTS:
        if Path(p).exists():
            return p
    return None


def _rendered_result_card():
    from PIL import Image, ImageDraw, ImageFont
    s = 2
    W, H = 1100 * s, 700 * s
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    f = lambda pt: ImageFont.truetype(_font(), pt * s)  # noqa: E731
    d.text((550 * s, 230 * s), "Deși ai obținut un scor bun, nu ai completat nivelul.", font=f(20),
           fill=(245, 245, 245), anchor="mm")
    pw, ph = 170 * s, 46 * s
    px, py = 550 * s - pw // 2, 320 * s
    d.rounded_rectangle((px, py, px + pw - 1, py + ph - 1), radius=ph // 2, fill=(238, 238, 240))
    d.text((550 * s, py + ph // 2), "Începe din nou", font=f(16), fill=(30, 30, 34), anchor="mm")
    return np.asarray(im)


class _RealOcrResultCard:
    def reader(self):
        raise NotImplementedError

    def test_rendered_result_card(self):
        rgb = _rendered_result_card()
        boxes = self.reader().read(rgb)
        print("ocr", [(b.text, tuple(round(v) for v in b.rect)) for b in boxes])
        fixed = FakeReader(boxes)
        b = find_game_button(rgb, reader=fixed, require_context=True, game="flow")
        self.assertIsNotNone(b, (detect_game_button(rgb, reader=fixed, game="flow"), [x.text for x in boxes]))
        self.assertEqual(button_kind(b), "restart")
        self.assertIsNone(find_game_button(rgb, reader=fixed, require_context=True, game="maze"))


@unittest.skipUnless(sys.platform == "darwin" and importlib.util.find_spec("Vision") is not None,
                     "Apple Vision not available")
@unittest.skipUnless(_font() is not None, "no TrueType font")
class RealVisionResultCardTest(_RealOcrResultCard, unittest.TestCase):
    def reader(self):
        return MacTextReader()


@unittest.skipUnless(os.environ.get("ARENA_LIVE_PLATFORM_TESTS") == "1" and sys.platform != "darwin",
                     "the OS's OCR engine on Windows/Linux (CI)")
@unittest.skipUnless(_font() is not None, "no TrueType font")
class PlatformOcrResultCardTest(_RealOcrResultCard, unittest.TestCase):
    """The same card through the cross-platform OCR layer (Windows OCR / Tesseract with its button pass)."""

    def reader(self):
        from arena_bot.platform.ocr import default_text_reader
        r = default_text_reader()
        if hasattr(r, "available") and not r.available():
            self.skipTest("no OCR engine on this machine")
        return r


if __name__ == "__main__":
    unittest.main()
