"""Tests for arena_bot.restart_vision.

Pure tests draw synthetic frames with OpenCV and inject a fake OCR reader, so
they run anywhere. ``RealVisionOCRTest`` exercises Apple Vision on macOS only
when the PyObjC Vision bridge is installed (skipped otherwise).
"""

from __future__ import annotations

import contextlib
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from arena_bot import restart_vision as rv
from arena_bot.restart_vision import (
    MacTextReader,
    RestartButton,
    TextBox,
    TextRecognitionUnavailableError,
    detect_restart_button,
    find_restart_button,
    matches_context_heading,
    matches_label,
    normalize_text,
)

BG = (34, 34, 40)  # dark blurred game panel


class FakeReader:
    def __init__(self, boxes):
        self.boxes = list(boxes)
        self.calls = []

    def read(self, rgb):
        self.calls.append(rgb)
        return list(self.boxes)


def canvas(w=900, h=700, color=BG):
    img = np.empty((h, w, 3), dtype=np.uint8)
    img[:] = color
    return img


def stadium_mask(shape, rect, radius=None):
    x, y, w, h = rect
    r = h // 2 if radius is None else radius
    m = np.zeros(shape[:2], dtype=np.uint8)
    cv2.rectangle(m, (x + r, y), (x + w - 1 - r, y + h - 1), 1, cv2.FILLED)
    cv2.rectangle(m, (x, y + r), (x + w - 1, y + h - 1 - r), 1, cv2.FILLED)
    for cx, cy in ((x + r, y + r), (x + w - 1 - r, y + r), (x + r, y + h - 1 - r), (x + w - 1 - r, y + h - 1 - r)):
        cv2.circle(m, (cx, cy), r, 1, cv2.FILLED)
    return m.astype(bool)


def put_text(img, text_rect, label, color):
    """Draw Hershey glyphs filling ``text_rect`` (stand-in for real glyph pixels)."""
    x, y, w, h = text_rect
    font = cv2.FONT_HERSHEY_SIMPLEX
    thick = max(1, h // 8)
    (tw, th), base = cv2.getTextSize(label, font, 1.0, thick)
    scale = min(w / tw, h / (th + base))
    cv2.putText(img, label, (x, y + int(round(th * scale))), font, scale, color, thick, cv2.LINE_AA)


def text_size(label, text_h):
    font = cv2.FONT_HERSHEY_SIMPLEX
    thick = max(1, text_h // 8)
    (tw, th), base = cv2.getTextSize(label, font, 1.0, thick)
    scale = text_h / (th + base)
    return int(round(tw * scale)), text_h


def draw_button(img, center, text_h=32, *, label="Incepe din nou", top=(246, 246, 246), bottom=None,
                text_color=(28, 28, 32), pad_x=None, pill_h=None, radius=None):
    """Draw a pill with dark text; return (text_rect, pill_rect)."""
    tw, th = text_size(label, text_h)
    pad_x = int(round(text_h * 1.0)) if pad_x is None else pad_x
    pw = tw + 2 * pad_x
    ph = int(round(text_h * 2.4)) if pill_h is None else pill_h
    cx, cy = center
    pill = (int(cx - pw / 2), int(cy - ph / 2), pw, ph)
    mask = stadium_mask(img.shape, pill, radius)
    bottom = top if bottom is None else bottom
    rows = np.linspace(0.0, 1.0, img.shape[0])[:, None]
    t = np.clip((rows - pill[1] / img.shape[0]) * img.shape[0] / max(1, ph), 0, 1)
    grad = (np.array(top, float)[None, None, :] * (1 - t[..., None]) + np.array(bottom, float)[None, None, :] * t[..., None])
    grad = np.broadcast_to(grad, img.shape).astype(np.uint8)
    img[mask] = grad[mask]
    text_rect = (int(cx - tw / 2), int(cy - th / 2), tw, th)
    put_text(img, text_rect, label, text_color)
    return text_rect, pill


def assert_rect_close(tc, got, want, tol):
    for g, w in zip(got, want):
        tc.assertLessEqual(abs(g - w), tol, f"{got} vs {want}")


# ----------------------------------------------------------------------------- normalisation

class NormalizationTest(unittest.TestCase):
    def test_accented_and_unaccented_variants_match(self):
        for s in ("Începe din nou", "Incepe din nou", "începe din nou", "INCEPE  DIN\tNOU",
                  "  Începe din nou  ", "Începe din nou", "lncepe din nou"):
            self.assertTrue(matches_label(s), s)

    def test_wrong_phrases_and_extra_words_rejected(self):
        for s in ("Începe din nou acum", "Începe", "din nou", "Începe jocul", "Începe din nou!",
                  "Start", "Cumpără", "Revendică premiul", "Joacă din nou", "Incepedin nou",
                  "lncepe din noul", "1ncepe din nou", "Reîncepe din nou"):
            self.assertFalse(matches_label(s), s)

    def test_romanian_diacritics_strip(self):
        self.assertEqual(normalize_text("Ștefan  ȚARĂ şi ţară âî"), "stefan tara si tara ai")

    def test_context_heading(self):
        for s in ("Ai rămas fără încercări...", "AI RAMAS FARA INCERCARI", "Ai rămas fără încercări…",
                  "ai ramas fara incercari!"):
            self.assertTrue(matches_context_heading(s), s)
        for s in ("Ai rămas fără vieți", "Nu ai rămas fără încercări", "Ai rămas"):
            self.assertFalse(matches_context_heading(s), s)


# ----------------------------------------------------------------------------- detection

class DetectionTest(unittest.TestCase):
    def detect(self, img, boxes, **kw):
        return detect_restart_button(img, reader=FakeReader(boxes), **kw)

    def test_white_pill_returns_pill_bounds_not_text_bounds(self):
        img = canvas()
        text, pill = draw_button(img, (450, 500))
        det = self.detect(img, [TextBox("Începe din nou", text, 1.0)])
        self.assertEqual(det.reason, "ok")
        b = det.button
        self.assertIsInstance(b, RestartButton)
        assert_rect_close(self, b.rect, pill, 2)
        self.assertGreater(b.rect[3], text[3] * 1.5)
        cx, cy = b.center
        self.assertAlmostEqual(cx, pill[0] + pill[2] / 2, delta=2)
        self.assertAlmostEqual(cy, pill[1] + pill[3] / 2, delta=2)
        self.assertEqual(b.text, "Începe din nou")
        self.assertEqual(b.confidence, 1.0)

    def test_gray_gradient_pill(self):
        img = canvas()
        text, pill = draw_button(img, (420, 380), top=(238, 238, 240), bottom=(176, 176, 180))
        b = find_restart_button(img, reader=FakeReader([TextBox("Incepe din nou", text, 0.5)]))
        self.assertIsNotNone(b)
        assert_rect_close(self, b.rect, pill, 2)

    def test_split_words_on_same_line(self):
        img = canvas()
        text, pill = draw_button(img, (450, 500))
        x, y, w, h = text
        a, c = int(w * 0.45), int(w * 0.72)
        words = [TextBox("Începe", (x, y, a - 8, h), 1.0),
                 TextBox("din", (x + a, y + 1, c - a - 8, h - 2), 0.9),
                 TextBox("nou", (x + c, y, w - c, h), 1.0)]
        b = find_restart_button(img, reader=FakeReader(list(reversed(words))))
        self.assertIsNotNone(b)
        assert_rect_close(self, b.rect, pill, 2)
        self.assertEqual(b.text, "Începe din nou")
        self.assertEqual(b.confidence, 0.9)
        two = [TextBox("Începe din", (x, y, c - 8, h), 1.0), TextBox("nou", (x + c, y, w - c, h), 1.0)]
        self.assertIsNotNone(find_restart_button(img, reader=FakeReader(two)))

    def test_split_words_with_extra_neighbour_rejected(self):
        img = canvas()
        text, _ = draw_button(img, (450, 500), label="Incepe din nou acum")
        x, y, w, h = text
        q = w // 4
        words = [TextBox("Începe", (x, y, q - 6, h), 1.0), TextBox("din", (x + q, y, q - 6, h), 1.0),
                 TextBox("nou", (x + 2 * q, y, q - 6, h), 1.0), TextBox("acum", (x + 3 * q, y, q, h), 1.0)]
        self.assertIsNone(find_restart_button(img, reader=FakeReader(words)))

    def test_words_on_different_lines_not_joined(self):
        img = canvas()
        text, _ = draw_button(img, (450, 500))
        x, y, w, h = text
        boxes = [TextBox("Începe din", (x, y, w // 2, h), 1.0), TextBox("nou", (x + w // 2, y + 3 * h, w // 4, h), 1.0)]
        self.assertEqual(self.detect(img, boxes).reason, "no_label")

    def test_duplicate_reports_of_same_button_dedupe(self):
        img = canvas()
        text, pill = draw_button(img, (450, 500))
        x, y, w, h = text
        boxes = [TextBox("Începe din nou", text, 1.0),
                 TextBox("Începe", (x, y, int(w * 0.4), h), 1.0),
                 TextBox("din nou", (x + int(w * 0.48), y, w - int(w * 0.48), h), 1.0)]
        b = find_restart_button(img, reader=FakeReader(boxes))
        self.assertIsNotNone(b)
        assert_rect_close(self, b.rect, pill, 2)

    def test_text_without_button_is_not_a_target(self):
        img = canvas()
        tw, th = text_size("Incepe din nou", 32)
        rect = (300, 300, tw, th)
        put_text(img, rect, "Incepe din nou", (235, 235, 235))  # white chat/page text on dark
        self.assertIsNone(find_restart_button(img, reader=FakeReader([TextBox("Începe din nou", rect, 1.0)])))

    def test_dark_text_on_light_page_background_rejected(self):
        img = canvas(color=(245, 245, 245))
        tw, th = text_size("Incepe din nou", 32)
        rect = (300, 300, tw, th)
        put_text(img, rect, "Incepe din nou", (20, 20, 20))
        det = self.detect(img, [TextBox("Începe din nou", rect, 1.0)])
        self.assertIsNone(det.button)
        self.assertIn(det.reason, ("unbounded", "clipped"))

    def test_low_confidence(self):
        img = canvas()
        text, _ = draw_button(img, (450, 500))
        det = self.detect(img, [TextBox("Începe din nou", text, 0.3)])
        self.assertIsNone(det.button)
        self.assertEqual(det.reason, "low_confidence")
        self.assertIsNotNone(self.detect(img, [TextBox("Începe din nou", text, 0.3)], min_confidence=0.25).button)
        with self.assertRaises(ValueError):
            self.detect(img, [], min_confidence=0.0)

    def test_clipped_by_image_border(self):
        img = canvas()
        text, pill = draw_button(img, (450, 500))
        shift = pill[0] + 20  # pill starts 20 px off the left edge
        crop = img[:, shift:].copy()
        moved = (text[0] - shift, text[1], text[2], text[3])
        self.assertGreater(moved[0], 0)
        det = self.detect(crop, [TextBox("Începe din nou", moved, 1.0)])
        self.assertIsNone(det.button)
        self.assertEqual(det.reason, "clipped")
        # text box itself running off the frame
        det = self.detect(img, [TextBox("Începe din nou", (-5, text[1], text[2], text[3]), 1.0)])
        self.assertIsNone(det.button)

    def test_two_distinct_buttons_are_ambiguous(self):
        img = canvas(1000, 900)
        t1, _ = draw_button(img, (500, 250))
        t2, _ = draw_button(img, (500, 650))
        det = self.detect(img, [TextBox("Începe din nou", t1, 1.0), TextBox("Începe din nou", t2, 1.0)])
        self.assertIsNone(det.button)
        self.assertEqual(det.reason, "ambiguous")
        self.assertEqual(len(det.candidates), 2)

    def test_wrong_label_on_pill(self):
        for label in ("Incepe jocul", "Start", "Revendica premiul"):
            img = canvas()
            text, _ = draw_button(img, (450, 500), label=label)
            self.assertIsNone(find_restart_button(img, reader=FakeReader([TextBox(label, text, 1.0)])), label)
        img = canvas()
        text, _ = draw_button(img, (450, 500), label="Incepe din nou acum")
        self.assertIsNone(find_restart_button(img, reader=FakeReader([TextBox("Începe din nou acum", text, 1.0)])))

    def test_extra_text_inside_pill_rejected(self):
        img = canvas()
        text, pill = draw_button(img, (450, 500), pad_x=150)
        x, y, w, h = text
        extra = TextBox("Gratuit", (pill[0] + pill[2] - 120, y, 80, h), 1.0)
        det = self.detect(img, [TextBox("Începe din nou", text, 1.0), extra])
        self.assertIsNone(det.button)

    def test_disabled_dark_pill_and_low_contrast_text(self):
        img = canvas()
        text, _ = draw_button(img, (450, 500), top=(82, 82, 88), text_color=(150, 150, 150))
        self.assertIsNone(find_restart_button(img, reader=FakeReader([TextBox("Începe din nou", text, 1.0)])))
        img = canvas()
        text, _ = draw_button(img, (450, 500), top=(232, 232, 232), text_color=(200, 200, 200))
        det = self.detect(img, [TextBox("Începe din nou", text, 1.0)])
        self.assertIsNone(det.button)
        self.assertEqual(det.reason, "low_contrast")

    def test_coloured_pill_rejected(self):
        img = canvas()
        text, _ = draw_button(img, (450, 500), top=(250, 200, 40))  # yellow promo button
        self.assertIsNone(find_restart_button(img, reader=FakeReader([TextBox("Începe din nou", text, 1.0)])))

    def test_square_corners_rejected(self):
        img = canvas()
        text, _ = draw_button(img, (450, 500), radius=0)
        det = self.detect(img, [TextBox("Începe din nou", text, 1.0)])
        self.assertIsNone(det.button)
        self.assertEqual(det.reason, "not_rounded")

    def test_moderately_rounded_rect_accepted(self):
        img = canvas()
        text, pill = draw_button(img, (450, 500), radius=18)
        self.assertIsNotNone(find_restart_button(img, reader=FakeReader([TextBox("Începe din nou", text, 1.0)])))

    def test_varied_scales(self):
        for text_h in (12, 16, 24, 32, 48):
            img = canvas(1400, 900)
            text, pill = draw_button(img, (700, 450), text_h=text_h)
            b = find_restart_button(img, reader=FakeReader([TextBox("Începe din nou", text, 1.0)]))
            self.assertIsNotNone(b, text_h)
            assert_rect_close(self, b.rect, pill, 2)

    def test_tiny_rejected(self):
        img = canvas()
        text, _ = draw_button(img, (450, 500), text_h=6)
        det = self.detect(img, [TextBox("Începe din nou", text, 1.0)])
        self.assertIsNone(det.button)
        self.assertEqual(det.reason, "too_small")

    def test_unrealistic_padding_rejected(self):
        img = canvas()
        text, _ = draw_button(img, (450, 400), pill_h=32 * 6)  # huge card, not a button
        self.assertIsNone(find_restart_button(img, reader=FakeReader([TextBox("Începe din nou", text, 1.0)])))

    def test_input_formats_and_reader_contract(self):
        img = canvas()
        text, pill = draw_button(img, (450, 500))
        rgba = np.dstack([img, np.full(img.shape[:2], 255, np.uint8)])
        reader = FakeReader([TextBox("Începe din nou", text, 1.0)])
        self.assertIsNotNone(find_restart_button(rgba, reader=reader))
        self.assertEqual(reader.calls[0].shape, img.shape)
        self.assertEqual(reader.calls[0].dtype, np.uint8)
        self.assertIsNotNone(find_restart_button(img.astype(np.float32) / 255.0, reader=reader))
        with self.assertRaises(TypeError):
            find_restart_button(img, reader=FakeReader([("Începe din nou", text, 1.0)]))
        with self.assertRaises(ValueError):
            find_restart_button(img[..., 0], reader=reader)
        with self.assertRaises(ValueError):
            TextBox("x", (0, 0, -1, 4), 1.0)


class ContextTest(unittest.TestCase):
    def panel(self, heading=True, heading_dy=-420, heading_dx=0):
        img = canvas(1200, 1000)
        text, pill = draw_button(img, (600, 800))
        boxes = [TextBox("Începe din nou", text, 1.0)]
        if heading:
            boxes.append(TextBox("Ai rămas fără încercări...", (600 - 220 + heading_dx, 800 + heading_dy, 440, 40), 1.0))
        return img, boxes, pill

    def test_context_heading_above_required(self):
        img, boxes, pill = self.panel()
        b = find_restart_button(img, reader=FakeReader(boxes), require_context=True)
        self.assertIsNotNone(b)
        assert_rect_close(self, b.rect, pill, 2)

    def test_missing_context(self):
        img, boxes, _ = self.panel(heading=False)
        self.assertIsNotNone(find_restart_button(img, reader=FakeReader(boxes)))  # ROI scan
        det = detect_restart_button(img, reader=FakeReader(boxes), require_context=True)
        self.assertIsNone(det.button)
        self.assertEqual(det.reason, "no_context")

    def test_heading_below_or_far_away_is_not_context(self):
        for dy, dx in ((120, 0), (-1600, 0), (-420, 900)):
            img, boxes, _ = self.panel(heading_dy=dy, heading_dx=dx)
            self.assertIsNone(find_restart_button(img, reader=FakeReader(boxes), require_context=True), (dy, dx))

    def test_split_heading_counts(self):
        img, boxes, _ = self.panel(heading=False)
        boxes += [TextBox("Ai rămas", (400, 380, 180, 40), 1.0), TextBox("fără încercări…", (595, 380, 220, 40), 1.0)]
        self.assertIsNotNone(find_restart_button(img, reader=FakeReader(boxes), require_context=True))

    def test_context_disambiguates_unrelated_site_button(self):
        img = canvas(2000, 1200)
        panel_text, panel_pill = draw_button(img, (600, 900))
        site_text, _ = draw_button(img, (1650, 150))
        boxes = [TextBox("Începe din nou", panel_text, 1.0), TextBox("Începe din nou", site_text, 1.0),
                 TextBox("Ai rămas fără încercări...", (380, 450, 440, 40), 1.0)]
        self.assertIsNone(find_restart_button(img, reader=FakeReader(boxes)))  # ambiguous without context
        b = find_restart_button(img, reader=FakeReader(boxes), require_context=True)
        self.assertIsNotNone(b)
        assert_rect_close(self, b.rect, panel_pill, 2)


# ----------------------------------------------------------------------------- MacTextReader (fake bridge)

class _FakeRect:
    def __init__(self, x, y, w, h):
        self.origin = SimpleNamespace(x=x, y=y)
        self.size = SimpleNamespace(width=w, height=h)


class _FakeObservation:
    def __init__(self, text, conf, bbox):
        self._c = SimpleNamespace(string=lambda: text, confidence=lambda: conf)
        self._bbox = _FakeRect(*bbox)

    def topCandidates_(self, n):
        return [self._c]

    def boundingBox(self):
        return self._bbox


class _FakeRequest:
    observations: list = []

    def __init__(self):
        self.settings = {}
        self._results = None

    def setRecognitionLevel_(self, v): self.settings["level"] = v
    def setUsesLanguageCorrection_(self, v): self.settings["lc"] = v
    def setRecognitionLanguages_(self, v): self.settings["langs"] = list(v)
    def supportedRecognitionLanguagesAndReturnError_(self, err): return (["en-US", "fr-FR"], None)
    def results(self): return self._results


class _FakeHandler:
    def __init__(self, image):
        self.image = image

    def performRequests_error_(self, requests, err):
        for r in requests:
            r._results = list(_FakeRequest.observations)
        return (True, None)


def _fake_modules(log):
    def alloc_of(factory):
        return SimpleNamespace(alloc=lambda: SimpleNamespace(init=factory,
                                                             initWithCGImage_options_=lambda img, o: _FakeHandler(img)))
    req_holder = {}

    def make_request():
        req_holder["r"] = _FakeRequest()
        log.append(req_holder["r"])
        return req_holder["r"]

    vision = SimpleNamespace(
        VNRecognizeTextRequest=alloc_of(make_request),
        VNImageRequestHandler=alloc_of(None),
        VNRequestTextRecognitionLevelAccurate=0,
        VNRequestTextRecognitionLevelFast=1,
    )
    quartz = SimpleNamespace(
        CGDataProviderCreateWithCFData=lambda d: ("provider", d),
        CGColorSpaceCreateWithName=lambda n: "srgb",
        kCGColorSpaceSRGB="kSRGB",
        kCGImageAlphaNoneSkipLast=5,
        kCGBitmapByteOrderDefault=0,
        kCGRenderingIntentDefault=0,
        CGImageCreate=lambda *a: ("cgimage", a[0], a[1], a[4]),
    )
    foundation = SimpleNamespace(NSData=SimpleNamespace(dataWithBytes_length_=lambda b, n: (len(b), n)),
                                 NSDictionary=SimpleNamespace(dictionary=dict))
    objc = SimpleNamespace(autorelease_pool=contextlib.nullcontext)
    return (objc, foundation, quartz, vision)


class MacTextReaderFakeBridgeTest(unittest.TestCase):
    def test_bottom_left_normalised_to_top_left_pixels(self):
        log = []
        reader = MacTextReader(platform="darwin")
        reader._mods = _fake_modules(log)
        _FakeRequest.observations = [_FakeObservation("Începe din nou", 1.0, (0.25, 0.10, 0.5, 0.05))]
        img = np.zeros((1736, 2064, 3), np.uint8)  # native-2x window frame size
        boxes = reader.read(img)
        self.assertEqual(len(boxes), 1)
        x, y, w, h = boxes[0].rect
        self.assertAlmostEqual(x, 0.25 * 2064)
        self.assertAlmostEqual(w, 0.5 * 2064)
        self.assertAlmostEqual(h, 0.05 * 1736)
        self.assertAlmostEqual(y, (1 - 0.10 - 0.05) * 1736)  # near the bottom of the frame
        req = log[0]
        self.assertEqual(req.settings["langs"], ["en-US"])  # ro-RO filtered when unsupported
        self.assertFalse(req.settings["lc"])

    def test_unavailable_off_macos(self):
        with self.assertRaises(TextRecognitionUnavailableError):
            MacTextReader(platform="linux").read(np.zeros((10, 10, 3), np.uint8))
        self.assertFalse(MacTextReader(platform="linux").available())


# ----------------------------------------------------------------------------- real Apple Vision OCR

def _vision_available() -> bool:
    return sys.platform == "darwin" and importlib.util.find_spec("Vision") is not None


_FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Verdana.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def _font_path():
    for p in _FONT_CANDIDATES:
        if Path(p).exists():
            return p
    return None


def render_gameover_frame(scale=2):
    """Synthetic game-over panel with real glyphs (Pillow). Returns (rgb, pill_rect)."""
    from PIL import Image, ImageDraw, ImageFont

    W, H = 1032 * scale // 2 * 2, 868 * scale // 2 * 2
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    fp = _font_path()
    head = ImageFont.truetype(fp, 26 * scale)
    body = ImageFont.truetype(fp, 16 * scale)
    d.text((W // 2, 120 * scale), "Ai rămas fără încercări...", font=head, fill=(240, 240, 240), anchor="mm")
    d.text((W // 2, 260 * scale), "Deși ai obținut un scor bun, nu ai completat nivelul!", font=body,
           fill=(220, 220, 220), anchor="mm")
    pw, ph = 142 * scale, 44 * scale
    px, py = W // 2 - pw // 2, 340 * scale
    d.rounded_rectangle((px, py, px + pw - 1, py + ph - 1), radius=ph // 2, fill=(236, 236, 238))
    d.text((W // 2, py + ph // 2), "Începe din nou", font=body, fill=(30, 30, 34), anchor="mm")
    return np.asarray(im), (px, py, pw, ph)


@unittest.skipUnless(_vision_available(), "Apple Vision PyObjC bridge (pyobjc-framework-Vision) not installed")
@unittest.skipUnless(_font_path() is not None, "no Latin TrueType font found")
class RealVisionOCRTest(unittest.TestCase):
    def test_reads_label_and_finds_button_native_2x(self):
        rgb, pill = render_gameover_frame(scale=2)
        reader = MacTextReader()
        boxes = reader.read(rgb)
        texts = [b.text for b in boxes]
        self.assertTrue(any(matches_label(t) for t in texts), texts)
        b = find_restart_button(rgb, reader=reader, require_context=True)
        self.assertIsNotNone(b, detect_restart_button(rgb, reader=reader, require_context=True))
        assert_rect_close(self, b.rect, pill, 4)
        px, py, pw, ph = pill
        cx, cy = b.center
        self.assertTrue(px < cx < px + pw and py < cy < py + ph)

    def test_logical_1x_frame(self):
        rgb, pill = render_gameover_frame(scale=1)
        b = find_restart_button(rgb, reader=MacTextReader())
        self.assertIsNotNone(b)
        assert_rect_close(self, b.rect, pill, 3)


@unittest.skipIf(_vision_available(), "Vision bridge installed")
class DefaultReaderUnavailableTest(unittest.TestCase):
    def test_default_reader_raises_typed_error(self):
        from unittest import mock
        from arena_bot.platform import ocr
        saved = rv._DEFAULT_READER
        rv._DEFAULT_READER = None
        # Other OSes may have an OCR engine installed (Windows OCR, Tesseract): simulate none.
        none = (mock.patch.object(ocr, "default_text_reader", lambda: ocr.FallbackTextReader([]))
                if sys.platform != "darwin" else contextlib.nullcontext())
        try:
            with none, self.assertRaises(TextRecognitionUnavailableError):
                find_restart_button(canvas(100, 100))
        finally:
            rv._DEFAULT_READER = saved


if __name__ == "__main__":
    unittest.main()
