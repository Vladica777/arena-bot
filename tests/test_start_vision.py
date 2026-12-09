"""Tests for the intro "Începe acum" start button and the combined game-button helper.

Synthetic frames + injected fake OCR run anywhere; ``RealVisionStartTest`` renders
the intro panel with a real TrueType font and reads it with Apple Vision (macOS
with pyobjc-framework-Vision only).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

from arena_bot.restart_vision import (
    MacTextReader,
    RestartButton,
    TextBox,
    button_kind,
    detect_game_button,
    detect_start_button,
    find_game_button,
    find_restart_button,
    find_start_button,
    matches_label,
    matches_start_heading,
    matches_start_label,
)

BG = (34, 34, 40)


class FakeReader:
    def __init__(self, boxes):
        self.boxes = list(boxes)
        self.calls = 0

    def read(self, rgb):
        self.calls += 1
        return list(self.boxes)


class CountingReader:
    """Wraps a real reader and counts OCR passes."""

    def __init__(self, inner):
        self.inner = inner
        self.calls = 0

    def read(self, rgb):
        self.calls += 1
        return self.inner.read(rgb)


def canvas(w=1200, h=1000, color=BG):
    img = np.empty((h, w, 3), dtype=np.uint8)
    img[:] = color
    return img


def _text_size(label, text_h):
    thick = max(1, text_h // 8)
    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, thick)
    return int(round(tw * text_h / (th + base))), text_h


def draw_pill(img, center, label, text_h=32, fill=(244, 244, 246), text_color=(28, 28, 32), pad_x=None):
    """Light stadium with dark Hershey glyphs; returns (text_rect, pill_rect)."""
    tw, th = _text_size(label, text_h)
    pad_x = text_h if pad_x is None else pad_x
    pw, ph = tw + 2 * pad_x, int(round(text_h * 2.4))
    cx, cy = center
    px, py = int(cx - pw / 2), int(cy - ph / 2)
    r = ph // 2
    cv2.rectangle(img, (px + r, py), (px + pw - 1 - r, py + ph - 1), fill, cv2.FILLED)
    for x in (px + r, px + pw - 1 - r):
        cv2.circle(img, (x, py + r), r, fill, cv2.FILLED)
    text = (int(cx - tw / 2), int(cy - th / 2), tw, th)
    thick = max(1, th // 8)
    (gw, gh), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, thick)
    scale = min(tw / gw, th / (gh + base))
    cv2.putText(img, label, (text[0], text[1] + int(round(gh * scale))), cv2.FONT_HERSHEY_SIMPLEX,
                scale, text_color, thick, cv2.LINE_AA)
    return text, (px, py, pw, ph)


def heading_box(text, center_x, top, w=480, h=44, conf=1.0):
    return TextBox(text, (center_x - w / 2, top, w, h), conf)


def intro_panel(heading="Explorează IQOS Maze", *, cx=600, button_y=600, label="Începe acum",
                heading_top=None, heading_dx=0, img=None):
    """Intro panel: heading above, short description, start pill, "Vezi tutorial" below."""
    img = canvas() if img is None else img
    text, pill = draw_pill(img, (cx, button_y), label)
    boxes = [TextBox(label, text, 1.0),
             TextBox("Ghidează-te prin labirint și adună puncte.", (cx - 260, button_y - 130, 520, 30), 1.0),
             TextBox("Vezi tutorial", (cx - 80, button_y + 90, 160, 30), 1.0)]
    if heading is not None:
        top = button_y - 260 if heading_top is None else heading_top
        boxes.append(heading_box(heading, cx + heading_dx, top))
    return img, boxes, pill


def gameover_panel(img, cx, button_y=600, heading=True):
    text, pill = draw_pill(img, (cx, button_y), "Incepe din nou")
    boxes = [TextBox("Începe din nou", text, 1.0)]
    if heading:
        boxes.append(heading_box("Ai rămas fără încercări...", cx, button_y - 300, w=440))
    return boxes, pill


def assert_rect_close(tc, got, want, tol):
    for g, w in zip(got, want):
        tc.assertLessEqual(abs(g - w), tol, f"{got} vs {want}")


# ----------------------------------------------------------------------------- text matching

class StartTextTest(unittest.TestCase):
    def test_exact_start_label_variants(self):
        for s in ("Începe acum", "Incepe acum", "ÎNCEPE  ACUM", " începe\tacum ", "lncepe acum"):
            self.assertTrue(matches_start_label(s), s)

    def test_extra_words_and_other_start_labels_rejected(self):
        for s in ("Începe acum!", "Începe acum gratuit", "Începe", "acum", "Incepeacum", "Începe din nou",
                  "Începe jocul", "Start", "Start now", "Joacă acum", "Reîncepe acum", "1ncepe acum"):
            self.assertFalse(matches_start_label(s), s)
        self.assertFalse(matches_label("Începe acum"))  # old restart label stays strict

    def test_intro_headings(self):
        for s in ("Explorează IQOS Maze", "EXPLOREAZA IQOS FLOW", "Explorează  IQOS Flow.", "explorează iqos maze"):
            self.assertTrue(matches_start_heading(s), s)
        for s in ("Explorează", "IQOS Maze", "IQOS Flow", "IQOS", "Explorează IQOS", "Descoperă IQOS Flow",
                  "Explorează IQOS Maze acum", "Explorează IQOS Arena", "Ai rămas fără încercări"):
            self.assertFalse(matches_start_heading(s), s)


# ----------------------------------------------------------------------------- start detection

class StartDetectionTest(unittest.TestCase):
    def test_maze_and_flow_intro(self):
        for heading in ("Explorează IQOS Maze", "Explorează IQOS Flow"):
            img, boxes, pill = intro_panel(heading)
            reader = FakeReader(boxes)
            b = find_start_button(img, reader=reader)
            self.assertIsInstance(b, RestartButton, heading)
            assert_rect_close(self, b.rect, pill, 2)
            self.assertEqual(b.text, "Începe acum")
            self.assertEqual(button_kind(b), "start")
            self.assertEqual(reader.calls, 1)

    def test_split_label_words_join(self):
        img, boxes, pill = intro_panel()
        x, y, w, h = boxes[0].rect
        boxes[0:1] = [TextBox("acum", (x + w * 0.62, y, w * 0.38, h), 0.9), TextBox("Începe", (x, y, w * 0.55, h), 1.0)]
        b = find_start_button(img, reader=FakeReader(boxes))
        self.assertIsNotNone(b)
        self.assertEqual(b.text, "Începe acum")
        self.assertEqual(b.confidence, 0.9)

    def test_missing_heading_rejected(self):
        img, boxes, _ = intro_panel(heading=None)
        det = detect_start_button(img, reader=FakeReader(boxes))
        self.assertIsNone(det.button)
        self.assertEqual(det.reason, "no_context")

    def test_nav_tabs_and_generic_headings_are_not_context(self):
        img, boxes, _ = intro_panel(heading=None)
        nav = [TextBox("IQOS Maze", (440, 60, 140, 30), 1.0), TextBox("IQOS Flow", (620, 60, 140, 30), 1.0),
               TextBox("IQOS", (520, 300, 120, 40), 1.0)]
        for extra in ([], [heading_box("Explorează", 600, 340)], [heading_box("Descoperă IQOS Flow", 600, 340)],
                      [heading_box("Explorează IQOS", 600, 340)], [heading_box("Explorează IQOS Maze acum", 600, 340)]):
            reader = FakeReader(boxes + nav + extra)
            self.assertIsNone(find_start_button(img, reader=reader), extra)
        # Nav tabs reading as separate words next to each other are not a heading either.
        split_nav = [TextBox("Explorează", (300, 340, 200, 44), 1.0), TextBox("IQOS Maze", (900, 60, 140, 30), 1.0)]
        self.assertIsNone(find_start_button(img, reader=FakeReader(boxes + split_nav)))

    def test_heading_must_be_above_near_and_horizontally_close(self):
        # Pill height is 77 px (text_h 32 * 2.4); pill top = button_y - 38.
        cases = {
            "below": dict(button_y=600, heading_top=700),
            "too_far_above": dict(button_y=1800, heading_top=1800 - 38 - 15 * 77 - 44),
            "other_column": dict(button_y=600, heading_top=340, heading_dx=900),
        }
        for name, kw in cases.items():
            img, boxes, _ = intro_panel(img=canvas(2400, 2000), **kw)
            self.assertIsNone(find_start_button(img, reader=FakeReader(boxes)), name)
        img, boxes, _ = intro_panel(img=canvas(2400, 2000), button_y=1800, heading_top=1800 - 38 - 13 * 77 - 44)
        self.assertIsNotNone(find_start_button(img, reader=FakeReader(boxes)))  # within 14 heights
        # Same panel, split into word boxes on one line: accepted.
        img, boxes, _ = intro_panel(heading=None)
        boxes += [TextBox("Explorează", (380, 340, 210, 44), 1.0), TextBox("IQOS Flow", (610, 340, 200, 44), 1.0)]
        self.assertIsNotNone(find_start_button(img, reader=FakeReader(boxes)))

    def test_low_confidence_heading_or_label(self):
        img, boxes, _ = intro_panel(heading=None)
        boxes.append(heading_box("Explorează IQOS Maze", 600, 340, conf=0.3))
        self.assertIsNone(find_start_button(img, reader=FakeReader(boxes)))
        img, boxes, _ = intro_panel()
        boxes[0] = TextBox(boxes[0].text, boxes[0].rect, 0.3)
        self.assertEqual(detect_start_button(img, reader=FakeReader(boxes)).reason, "low_confidence")

    def test_wrong_or_extended_labels_on_pill_rejected(self):
        for label in ("Începe acum gratuit", "Start", "Începe jocul", "Începe din nou", "Joacă acum"):
            img, boxes, _ = intro_panel(label=label)
            self.assertIsNone(find_start_button(img, reader=FakeReader(boxes)), label)
        # Extra word as a separate box right next to the label.
        img, boxes, _ = intro_panel(label="Incepe acum gratuit")
        x, y, w, h = boxes[0].rect
        boxes[0:1] = [TextBox("Începe acum", (x, y, w * 0.6, h), 1.0), TextBox("gratuit", (x + w * 0.65, y, w * 0.35, h), 1.0)]
        self.assertIsNone(find_start_button(img, reader=FakeReader(boxes)))

    def test_extra_text_inside_pill_rejected(self):
        img = canvas()
        text, pill = draw_pill(img, (600, 600), "Incepe acum", pad_x=150)
        boxes = [TextBox("Începe acum", text, 1.0), heading_box("Explorează IQOS Maze", 600, 340),
                 TextBox("NOU", (pill[0] + pill[2] - 110, text[1], 70, text[3]), 1.0)]
        self.assertEqual(detect_start_button(img, reader=FakeReader(boxes)).reason, "extra_text")

    def test_label_without_pill_rejected(self):
        img = canvas()
        boxes = [TextBox("Începe acum", (500, 580, 200, 32), 1.0), heading_box("Explorează IQOS Maze", 600, 340)]
        self.assertIsNone(find_start_button(img, reader=FakeReader(boxes)))

    def test_require_context_false_unsupported(self):
        img, boxes, _ = intro_panel()
        reader = FakeReader(boxes)
        with self.assertRaises(ValueError):
            find_start_button(img, reader=reader, require_context=False)
        with self.assertRaises(ValueError):
            detect_start_button(img, reader=reader, require_context=False)
        self.assertEqual(reader.calls, 0)

    def test_two_intro_panels_ambiguous(self):
        img = canvas(2000, 1000)
        _, a, _ = intro_panel(img=img, cx=500, heading="Explorează IQOS Maze")
        _, b, _ = intro_panel(img=img, cx=1500, heading="Explorează IQOS Flow")
        det = detect_start_button(img, reader=FakeReader(a + b))
        self.assertIsNone(det.button)
        self.assertEqual(det.reason, "ambiguous")


# ----------------------------------------------------------------------------- old restart API unchanged

class RestartUnchangedTest(unittest.TestCase):
    def test_restart_ignores_start_pill(self):
        img, boxes, _ = intro_panel()
        for ctx in (False, True):
            self.assertIsNone(find_restart_button(img, reader=FakeReader(boxes), require_context=ctx))

    def test_restart_still_found_and_start_does_not_take_it(self):
        img = canvas()
        boxes, pill = gameover_panel(img, 600)
        b = find_restart_button(img, reader=FakeReader(boxes), require_context=True)
        assert_rect_close(self, b.rect, pill, 2)
        self.assertEqual(button_kind(b), "restart")
        self.assertIsNone(find_start_button(img, reader=FakeReader(boxes)))
        # intro heading does not make "Începe din nou" a start button
        boxes.append(heading_box("Explorează IQOS Maze", 600, 300))
        self.assertIsNone(find_start_button(img, reader=FakeReader(boxes)))

    def test_button_kind(self):
        self.assertIsNone(button_kind(None))
        self.assertIsNone(button_kind(RestartButton((0, 0, 10, 10), "Start", 1.0)))
        self.assertEqual(button_kind(RestartButton((0, 0, 10, 10), "lncepe acum", 1.0)), "start")


# ----------------------------------------------------------------------------- combined helper

class GameButtonTest(unittest.TestCase):
    def test_intro_returns_start_with_one_read(self):
        img, boxes, pill = intro_panel("Explorează IQOS Flow")
        reader = FakeReader(boxes)
        b = find_game_button(img, reader=reader)
        assert_rect_close(self, b.rect, pill, 2)
        self.assertEqual(button_kind(b), "start")
        self.assertEqual(reader.calls, 1)

    def test_gameover_returns_restart_with_one_read(self):
        img = canvas()
        boxes, pill = gameover_panel(img, 600)
        reader = FakeReader(boxes)
        b = find_game_button(img, reader=reader)
        assert_rect_close(self, b.rect, pill, 2)
        self.assertEqual(b.text, "Începe din nou")
        self.assertEqual(button_kind(b), "restart")
        self.assertEqual(reader.calls, 1)

    def test_context_flag_only_relaxes_restart(self):
        img = canvas()
        boxes, _ = gameover_panel(img, 600, heading=False)
        self.assertIsNone(find_game_button(img, reader=FakeReader(boxes)))
        self.assertEqual(button_kind(find_game_button(img, reader=FakeReader(boxes), require_context=False)), "restart")
        img, boxes, _ = intro_panel(heading=None)
        det = detect_game_button(img, reader=FakeReader(boxes), require_context=False)
        self.assertIsNone(det.button)
        self.assertEqual(det.reason, "restart:no_label;start:no_context")

    def test_both_kinds_visible_is_ambiguous(self):
        img = canvas(2000, 1000)
        restart, _ = gameover_panel(img, 500)
        _, start, _ = intro_panel(img=img, cx=1500)
        reader = FakeReader(restart + start)
        det = detect_game_button(img, reader=reader)
        self.assertIsNone(det.button)
        self.assertEqual(det.reason, "ambiguous")
        self.assertEqual(sorted(button_kind(c) for c in det.candidates), ["restart", "start"])
        self.assertEqual(reader.calls, 1)

    def test_ambiguous_within_one_kind_rejected(self):
        img = canvas(2000, 1000)
        _, a, _ = intro_panel(img=img, cx=500)
        _, b, _ = intro_panel(img=img, cx=1500, heading="Explorează IQOS Flow")
        self.assertIsNone(find_game_button(img, reader=FakeReader(a + b)))
        img = canvas(2000, 1000)
        r1, _ = gameover_panel(img, 500, heading=False)
        r2, _ = gameover_panel(img, 1500, heading=False)
        self.assertIsNone(find_game_button(img, reader=FakeReader(r1 + r2), require_context=False))

    def test_nothing_visible(self):
        det = detect_game_button(canvas(), reader=FakeReader([TextBox("IQOS Maze", (100, 50, 140, 30), 1.0)]))
        self.assertIsNone(det.button)
        self.assertEqual(det.reason, "no_label")
        with self.assertRaises(ValueError):
            find_game_button(canvas(), reader=FakeReader([]), min_confidence=0.0)


# ----------------------------------------------------------------------------- real Apple Vision OCR

_FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Verdana.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def _font_path():
    return next((p for p in _FONT_CANDIDATES if Path(p).exists()), None)


def _vision_available() -> bool:
    return sys.platform == "darwin" and importlib.util.find_spec("Vision") is not None


def render_intro_frame(scale=2, heading="Explorează IQOS Maze"):
    """Intro panel with real glyphs: nav tabs, heading, description, pill, "Vezi tutorial"."""
    from PIL import Image, ImageDraw, ImageFont

    W, H = 1032 * scale, 868 * scale
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    fp = _font_path()
    f = lambda pt: ImageFont.truetype(fp, pt * scale)  # noqa: E731
    d.text((W // 2 - 90 * scale, 40 * scale), "IQOS Maze", font=f(15), fill=(230, 230, 230), anchor="mm")
    d.text((W // 2 + 90 * scale, 40 * scale), "IQOS Flow", font=f(15), fill=(160, 160, 160), anchor="mm")
    if heading:
        d.text((W // 2, 200 * scale), heading, font=f(30), fill=(245, 245, 245), anchor="mm")
    d.text((W // 2, 260 * scale), "Ghidează-te prin labirint și adună cât mai multe puncte.", font=f(15),
           fill=(215, 215, 215), anchor="mm")
    pw, ph = 140 * scale, 44 * scale
    px, py = W // 2 - pw // 2, 320 * scale
    d.rounded_rectangle((px, py, px + pw - 1, py + ph - 1), radius=ph // 2, fill=(238, 238, 240))
    d.text((W // 2, py + ph // 2), "Începe acum", font=f(16), fill=(30, 30, 34), anchor="mm")
    d.text((W // 2, 410 * scale), "Vezi tutorial", font=f(15), fill=(225, 225, 225), anchor="mm")
    return np.asarray(im), (px, py, pw, ph)


@unittest.skipUnless(_vision_available(), "Apple Vision PyObjC bridge (pyobjc-framework-Vision) not installed")
@unittest.skipUnless(_font_path() is not None, "no Latin TrueType font found")
class RealVisionStartTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = MacTextReader()

    def test_maze_intro_native_2x(self):
        rgb, pill = render_intro_frame(2, "Explorează IQOS Maze")
        boxes = self.reader.read(rgb)
        texts = [b.text for b in boxes]
        self.assertTrue(any(matches_start_label(t) for t in texts), texts)
        self.assertTrue(any(matches_start_heading(t) for t in texts), texts)
        fixed = FakeReader(boxes)  # reuse the single real OCR pass for every API below
        b = find_start_button(rgb, reader=fixed)
        self.assertIsNotNone(b, detect_start_button(rgb, reader=fixed))
        assert_rect_close(self, b.rect, pill, 4)
        self.assertTrue(matches_start_label(b.text), b.text)
        self.assertIsNone(find_restart_button(rgb, reader=fixed, require_context=False))
        g = find_game_button(rgb, reader=fixed)
        self.assertEqual(g, b)
        self.assertEqual(button_kind(g), "start")

    def test_flow_intro_native_2x_one_read(self):
        rgb, pill = render_intro_frame(2, "Explorează IQOS Flow")
        reader = CountingReader(self.reader)
        b = find_game_button(rgb, reader=reader)
        self.assertIsNotNone(b, detect_game_button(rgb, reader=self.reader))
        assert_rect_close(self, b.rect, pill, 4)
        self.assertEqual(button_kind(b), "start")
        self.assertEqual(reader.calls, 1)

    def test_maze_intro_logical_1x(self):
        # (At 1x Vision reads the Flow heading as "...Flowa"; that is rejected by design, not fuzzed.)
        rgb, pill = render_intro_frame(1, "Explorează IQOS Maze")
        b = find_start_button(rgb, reader=self.reader)
        self.assertIsNotNone(b, detect_start_button(rgb, reader=self.reader))
        assert_rect_close(self, b.rect, pill, 3)

    def test_nav_tabs_only_rejected(self):
        rgb, _ = render_intro_frame(2, heading=None)
        boxes = self.reader.read(rgb)
        self.assertTrue(any(matches_start_label(b.text) for b in boxes), [b.text for b in boxes])
        det = detect_start_button(rgb, reader=FakeReader(boxes))
        self.assertIsNone(det.button)
        self.assertEqual(det.reason, "no_context")


if __name__ == "__main__":
    unittest.main()
