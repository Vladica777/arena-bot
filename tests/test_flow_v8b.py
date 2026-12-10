"""Snake v8b: the Snake page's "Începe acum" start button.

The Snake page (IQOS Arena, daily game) shows "IQOS Arena / Premii zilnice garantate", a short description and
an "Începe acum" pill before the game mounts. The start detector only accepted the Maze/Flow intro headings
("Explorează IQOS ..."), so the bot never pressed it. With ``game="flow"`` the Snake heading is accepted too;
the Maze path and every other heading stay strict.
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

from arena_bot import restart_vision  # noqa: E402
from arena_bot.native import Rect  # noqa: E402
from arena_bot.restart import RestartAutomation  # noqa: E402
from arena_bot.restart_vision import (MacTextReader, TextBox, button_kind, detect_game_button,  # noqa: E402
                                      find_game_button, find_start_button)

BG = (40, 52, 56)


class FakeReader:
    def __init__(self, boxes):
        self.boxes = list(boxes)

    def read(self, rgb):
        return list(self.boxes)


def draw_art(img, x0=900, y0=300, size=560):
    """The Snake page's art: a flat grey board with a few cyan sprites (v9 requires it next to the card)."""
    img[y0:y0 + size, x0:x0 + size] = (100, 100, 100)
    for k in range(6):
        cv2.circle(img, (x0 + 80 + 40 * k, y0 + 400), 14, (0, 170, 180), 4)
    cv2.circle(img, (x0 + 380, y0 + 150), 14, (0, 170, 180), 4)


def snake_card(w=1600, h=1200, cx=420, button_y=640, heading=("IQOS Arena", "Premii zilnice garantate"),
               label="Începe acum", art=True):
    """Synthetic Snake intro card (pixel frame + the OCR boxes a reader would return)."""
    img = np.empty((h, w, 3), np.uint8)
    img[:] = BG
    if art:
        draw_art(img)
    th = 32
    tw = 230
    pw, ph = tw + 2 * th, int(th * 2.4)
    px, py = cx - pw // 2, button_y - ph // 2
    r = ph // 2
    fill = (244, 244, 246)
    cv2.rectangle(img, (px + r, py), (px + pw - 1 - r, py + ph - 1), fill, cv2.FILLED)
    for x in (px + r, px + pw - 1 - r):
        cv2.circle(img, (x, py + r), r, fill, cv2.FILLED)
    cv2.putText(img, "Incepe acum", (cx - tw // 2, button_y + th // 2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 1.05,
                (28, 28, 32), 3, cv2.LINE_AA)
    boxes = [TextBox(label, (cx - tw / 2, button_y - th / 2, tw, th), 0.95),
             TextBox("Distrează-te, acumulează puncte, urcă în clasament", (cx - 300, button_y - 150, 600, 30), 1.0),
             TextBox("Vezi tutorial", (1100, 900, 160, 30), 1.0)]
    for i, line in enumerate(heading):
        boxes.append(TextBox(line, (cx - 240, button_y - 330 + i * 60, 480, 48), 1.0))
    return img, boxes, (px, py, pw, ph)


class SnakeStartDetectionTests(unittest.TestCase):
    def tearDown(self):
        restart_vision.SNAKE_START = True

    def test_snake_card_start_found_in_snake_mode(self):
        img, boxes, pill = snake_card()
        b = find_game_button(img, reader=FakeReader(boxes), game="flow")
        self.assertIsNotNone(b, detect_game_button(img, reader=FakeReader(boxes), game="flow"))
        self.assertEqual(button_kind(b), "start")
        for g, w in zip(b.rect, pill):
            self.assertLessEqual(abs(g - w), 3)

    def test_ocr_variants_of_label_and_heading(self):
        for label in ("Incepe acum", "lncepe acum", "ÎNCEPE ACUM"):
            for heading in (("IQOS Arena", "Premii zilnice garantate"), ("IQOS Arena Premii zilnice garantate",),
                            ("IQOS Arena", "PREMII ZILNICE GARANTATE")):
                img, boxes, _ = snake_card(heading=heading, label=label)
                self.assertIsNotNone(find_start_button(img, reader=FakeReader(boxes), game="flow"),
                                     (label, heading))

    def test_maze_mode_and_switch_off_stay_strict(self):
        img, boxes, _ = snake_card()
        self.assertIsNone(find_game_button(img, reader=FakeReader(boxes)))              # no game given
        self.assertIsNone(find_game_button(img, reader=FakeReader(boxes), game="maze"))
        restart_vision.SNAKE_START = False
        self.assertIsNone(find_game_button(img, reader=FakeReader(boxes), game="flow"))

    def test_other_headings_are_not_context(self):
        for heading in (("IQOS Arena",), ("Premii zilnice",), ("5x Premii zilnice",), ("Premii instant",)):
            img, boxes, _ = snake_card(heading=heading)
            self.assertIsNone(find_start_button(img, reader=FakeReader(boxes), game="flow"), heading)


class IO:
    """Two displays' worth of nothing except the Snake card on the full-screen capture."""

    def __init__(self, card):
        self.card = card
        self.clicks = []

    def displays(self):
        return [Rect(0, 0, 800, 600)]

    def capture(self, bounds, native=False):
        if tuple(bounds) == (0, 0, 800, 600):
            return self.card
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


class SnakeArtTests(unittest.TestCase):
    """v9: the sort game's page has the same heading; only the Snake page shows the grey board art."""

    def tearDown(self):
        restart_vision.SNAKE_ART = True

    def test_without_the_art_the_heading_is_not_enough(self):
        img, boxes, _ = snake_card(art=False)
        det = detect_game_button(img, reader=FakeReader(boxes), game="flow")
        self.assertIsNone(det.button)
        self.assertIn("no_snake_art", det.reason)
        restart_vision.SNAKE_ART = False
        self.assertIsNotNone(find_game_button(img, reader=FakeReader(boxes), game="flow"))

    def test_grey_panel_without_cyan_is_not_the_art(self):
        img, boxes, _ = snake_card(art=False)
        img[300:860, 900:1460] = (100, 100, 100)
        self.assertIsNone(find_game_button(img, reader=FakeReader(boxes), game="flow"))

    def test_maze_intro_needs_no_art(self):
        img, boxes, _ = snake_card(art=False, heading=("Explorează IQOS Maze",))
        self.assertIsNotNone(find_game_button(img, reader=FakeReader(boxes), game="flow"))


class SnakeStartAutomationTests(unittest.TestCase):
    def bot(self):
        return NS(state=None, recovering=True, invalidate_view=Mock(), new_round=Mock(), request_fresh_plan=Mock())

    def run_ticks(self, game):
        img, boxes, pill = snake_card()
        io = IO(img)
        a = RestartAutomation(reader=FakeReader(boxes), poll_seconds=.3, game=game)
        out = [a.tick(io, self.bot(), (100, 100, 300, 300), now=t) for t in (0.0, 2.1, 4.2)]
        return io, out, pill

    def test_snake_mode_clicks_the_card_button(self):
        io, out, pill = self.run_ticks("flow")
        self.assertEqual(len(io.clicks), 1)
        self.assertTrue(any("Start clicked" in u.message for u in out), [u.message for u in out])
        x, y = io.clicks[0]                              # logical points: pixel / 2
        self.assertAlmostEqual(x, (pill[0] + pill[2] / 2) / 2, delta=2)
        self.assertAlmostEqual(y, (pill[1] + pill[3] / 2) / 2, delta=2)

    def test_maze_mode_never_clicks_it(self):
        io, _out, _ = self.run_ticks("maze")
        self.assertEqual(io.clicks, [])


_FONTS = ("/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
          r"C:\Windows\Fonts\arial.ttf",
          "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf",
          "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")


def _font():
    for p in _FONTS:
        if Path(p).exists():
            return p
    return None


def _rendered_snake_card():
    """The Snake intro card drawn with a real font, for a real OCR engine."""
    from PIL import Image, ImageDraw, ImageFont
    s = 2
    W, H = 1100 * s, 700 * s
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    f = lambda pt: ImageFont.truetype(_font(), pt * s)  # noqa: E731
    x0 = 120 * s
    d.text((x0, 150 * s), "IQOS Arena", font=f(34), fill=(245, 245, 245))
    d.text((x0, 195 * s), "Premii zilnice garantate", font=f(34), fill=(245, 245, 245))
    d.text((x0, 260 * s), "Distrează-te, acumulează puncte, urcă în clasament", font=f(15), fill=(215, 215, 215))
    pw, ph = 150 * s, 46 * s
    px, py = x0, 320 * s
    d.rounded_rectangle((px, py, px + pw - 1, py + ph - 1), radius=ph // 2, fill=(238, 238, 240))
    d.text((px + pw // 2, py + ph // 2), "Începe acum", font=f(16), fill=(30, 30, 34), anchor="mm")
    d.text((700 * s, 600 * s), "Vezi tutorial", font=f(15), fill=(225, 225, 225))
    d.rectangle((560 * s, 120 * s, 1000 * s, 480 * s), fill=(100, 100, 100))      # the Snake page art
    for k in range(6):
        d.ellipse(((600 + 30 * k) * s, 400 * s, (620 + 30 * k) * s, 420 * s), outline=(0, 170, 180), width=4)
    return np.asarray(im)


class _RealOcrSnakeCard:
    def reader(self):
        raise NotImplementedError

    def test_rendered_snake_card(self):
        rgb = _rendered_snake_card()
        boxes = self.reader().read(rgb)
        print("ocr", [(b.text, tuple(round(v) for v in b.rect)) for b in boxes])
        fixed = FakeReader(boxes)
        b = find_game_button(rgb, reader=fixed, game="flow")
        self.assertIsNotNone(b, (detect_game_button(rgb, reader=fixed, game="flow"), [x.text for x in boxes]))
        self.assertEqual(button_kind(b), "start")
        self.assertIsNone(find_game_button(rgb, reader=fixed, game="maze"))


@unittest.skipUnless(sys.platform == "darwin" and importlib.util.find_spec("Vision") is not None,
                     "Apple Vision not available")
@unittest.skipUnless(_font() is not None, "no TrueType font")
class RealVisionSnakeCardTest(_RealOcrSnakeCard, unittest.TestCase):
    def reader(self):
        return MacTextReader()


@unittest.skipUnless(os.environ.get("ARENA_LIVE_PLATFORM_TESTS") == "1" and sys.platform != "darwin",
                     "the OS's OCR engine on Windows/Linux (CI)")
@unittest.skipUnless(_font() is not None, "no TrueType font")
class PlatformOcrSnakeCardTest(_RealOcrSnakeCard, unittest.TestCase):
    """The same card through the cross-platform OCR layer (Windows OCR / Tesseract / RapidOCR)."""

    def reader(self):
        from arena_bot.platform.ocr import default_text_reader
        r = default_text_reader()
        if hasattr(r, "available") and not r.available():
            self.skipTest("no OCR engine on this machine")
        return r


class LevelEventStaleHudTests(unittest.TestCase):
    def test_stale_level_at_round_start_is_not_a_level_change(self):
        from arena_bot import flow_rec
        sys.path.insert(0, str(HERE))
        from test_flow_v8 import _Ctl, _Rec
        rec = _Rec()
        fr = flow_rec.FlowRecorder(rec)
        for level in (2, 1, 1, 2):                  # previous round's HUD, new round, then the real level 2
            ctl = _Ctl(level, ())
            fr._level_events(ctl, ctl.tracker.last_detection, {}, ((5, 6),))
        self.assertEqual([(e["frm"], e["to"]) for e in rec.events if e["ev"] == "level_change"], [(1, 2)])


if __name__ == "__main__":
    unittest.main()
