"""OCR engine selection and result parsing (no OCR engine needed; engines are faked)."""
from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from arena_bot import restart_vision
from arena_bot.platform import ocr
from arena_bot.restart_vision import MacTextReader, TextBox, TextRecognitionUnavailableError


class SelectionTest(unittest.TestCase):
    def test_macos_keeps_apple_vision(self):
        self.assertIsInstance(ocr.default_text_reader("darwin"), MacTextReader)

    def test_windows_and_linux_order(self):
        r = ocr.default_text_reader("win32")
        self.assertEqual([type(x) for x in r.readers],
                         [ocr.WindowsTextReader, ocr.TesseractTextReader, ocr.RapidTextReader])
        r = ocr.default_text_reader("linux")
        self.assertEqual([type(x) for x in r.readers], [ocr.TesseractTextReader, ocr.RapidTextReader])

    def test_fallback_uses_first_available(self):
        class Broken:
            name = "broken"

            def ensure(self):
                raise TextRecognitionUnavailableError("not installed")

        class Works:
            name = "works"

            def ensure(self):
                pass

            def read(self, rgb):
                return [TextBox("Scor 12", (1, 2, 3, 4), 0.9)]

        r = ocr.FallbackTextReader([Broken(), Works()])
        self.assertEqual(r.read(np.zeros((8, 8, 3), np.uint8))[0].text, "Scor 12")
        self.assertEqual(r.name, "works")
        self.assertTrue(r.available())

    def test_no_engine_is_a_typed_error_with_hints(self):
        class Broken:
            name = "Tesseract"

            def ensure(self):
                raise TextRecognitionUnavailableError("the tesseract program was not found (apt install ...)")

        r = ocr.FallbackTextReader([Broken()])
        with self.assertRaises(TextRecognitionUnavailableError) as cm:
            r.read(np.zeros((8, 8, 3), np.uint8))
        self.assertIn("tesseract program", str(cm.exception))
        self.assertFalse(r.available())

    def test_windows_reader_off_windows(self):
        with self.assertRaises(TextRecognitionUnavailableError):
            ocr.WindowsTextReader(platform="linux").ensure()

    def test_default_reader_uses_ensure_for_other_engines(self):
        fake = mock.Mock(spec=["ensure", "read"])
        with mock.patch.object(restart_vision, "_DEFAULT_READER", None), \
                mock.patch("arena_bot.platform.ocr.default_text_reader", return_value=fake):
            self.assertIs(restart_vision._default_reader(), fake)
        fake.ensure.assert_called_once()


class ParsingTest(unittest.TestCase):
    def test_tesseract_lines(self):
        data = {
            "text": ["", "Începe", "din", "nou", "Scor", "7", "x"],
            "conf": ["-1", "91", "88", "90", "80", "70", "-1"],
            "block_num": [1, 1, 1, 1, 2, 2, 2],
            "par_num": [1, 1, 1, 1, 1, 1, 1],
            "line_num": [1, 1, 1, 1, 1, 1, 1],
            "left": [0, 100, 180, 230, 10, 70, 0],
            "top": [0, 50, 52, 50, 10, 10, 0],
            "width": [0, 70, 40, 45, 50, 12, 5],
            "height": [0, 20, 18, 20, 16, 16, 5],
        }
        boxes = ocr.lines_from_tesseract(data, f=2.0)
        self.assertEqual([b.text for b in boxes], ["Începe din nou", "Scor 7"])
        self.assertEqual(boxes[0].rect, (50.0, 25.0, 87.5, 10.0))
        self.assertAlmostEqual(boxes[0].confidence, (91 + 88 + 90) / 300)
        self.assertTrue(restart_vision.matches_label(boxes[0].text))

    def test_rapidocr_both_shapes(self):
        box = [[10, 20], [110, 20], [110, 40], [10, 40]]
        old = ([[box, "Timp 45", 0.93]], [0.1, 0.2])
        new = SimpleNamespace(boxes=np.asarray([box], float), txts=("Timp 45",), scores=(0.93,))
        for result in (old, new):
            boxes = ocr.lines_from_rapidocr(result, f=1.0)
            self.assertEqual(len(boxes), 1)
            self.assertEqual(boxes[0].text, "Timp 45")
            self.assertEqual(boxes[0].rect, (10.0, 20.0, 100.0, 20.0))
        self.assertEqual(ocr.lines_from_rapidocr((None, None)), [])

    def test_prepare_resizes_small_and_large_images(self):
        small, f = ocr._prepare(np.zeros((40, 300, 3), np.uint8))
        self.assertEqual(f, 4.0)
        self.assertEqual(small.shape, (160, 1200, 3))
        big, f = ocr._prepare(np.zeros((2400, 4800, 3), np.uint8))
        self.assertEqual(f, 0.5)
        self.assertEqual(big.shape, (1200, 2400, 3))
        same, f = ocr._prepare(np.zeros((300, 400, 3), np.uint8))
        self.assertEqual((f, same.shape), (1.0, (300, 400, 3)))


class FakeWinRT:
    """Minimal fake of the winrt modules used by WindowsTextReader."""

    def __init__(self, supported=("en-US",)):
        fake = self

        class Language:
            def __init__(self, tag):
                self.tag = tag

        class Engine:
            def __init__(self, tag):
                self.tag = tag

            def recognize_async(self, bitmap):
                async def run():
                    fake.bitmaps.append(bitmap)
                    word = lambda x, y, w, h: SimpleNamespace(bounding_rect=SimpleNamespace(x=x, y=y, width=w, height=h))
                    return SimpleNamespace(lines=[
                        SimpleNamespace(text="Vieți 3", words=[word(40, 8, 60, 20), word(110, 8, 16, 20)]),
                        SimpleNamespace(text=" ", words=[word(0, 0, 1, 1)]),
                    ])
                return run()

        class OcrEngine:
            @staticmethod
            def is_language_supported(lang):
                return lang.tag in supported

            @staticmethod
            def try_create_from_language(lang):
                return Engine(lang.tag)

            @staticmethod
            def try_create_from_user_profile_languages():
                return Engine("profile")

        class DataWriter:
            def __init__(self):
                self.data = b""

            def write_bytes(self, data):
                self.data += bytes(data)

            def detach_buffer(self):
                return self.data

        class SoftwareBitmap:
            @staticmethod
            def create_copy_from_buffer(buf, fmt, w, h):
                return SimpleNamespace(buf=buf, fmt=fmt, w=w, h=h)

        self.bitmaps = []
        self.mods = (SimpleNamespace(OcrEngine=OcrEngine), SimpleNamespace(Language=Language),
                     SimpleNamespace(SoftwareBitmap=SoftwareBitmap, BitmapPixelFormat=SimpleNamespace(BGRA8="bgra8")),
                     SimpleNamespace(DataWriter=DataWriter))


class WindowsOcrTest(unittest.TestCase):
    def test_lines_and_language_choice(self):
        fake = FakeWinRT(supported=("en-US",))
        reader = ocr.WindowsTextReader(platform="win32", modules=fake.mods)
        boxes = reader.read(np.zeros((300, 400, 3), np.uint8))
        self.assertEqual(reader.engine().tag, "en-US")             # Romanian OCR not installed: English
        self.assertEqual([b.text for b in boxes], ["Vieți 3"])
        self.assertEqual(boxes[0].rect, (40.0, 8.0, 86.0, 20.0))
        self.assertEqual(boxes[0].confidence, 1.0)
        bmp = fake.bitmaps[0]
        self.assertEqual((bmp.w, bmp.h, bmp.fmt, len(bmp.buf)), (400, 300, "bgra8", 400 * 300 * 4))

    def test_small_strip_is_enlarged_and_rects_mapped_back(self):
        fake = FakeWinRT(supported=("ro",))
        reader = ocr.WindowsTextReader(platform="win32", modules=fake.mods)
        boxes = reader.read(np.zeros((40, 400, 3), np.uint8))
        self.assertEqual(reader.engine().tag, "ro")
        self.assertEqual(fake.bitmaps[0].h, 160)
        self.assertEqual(boxes[0].rect, (10.0, 2.0, 21.5, 5.0))

    def test_profile_languages_fallback(self):
        fake = FakeWinRT(supported=())
        reader = ocr.WindowsTextReader(platform="win32", modules=fake.mods)
        self.assertEqual(reader.engine().tag, "profile")


def _card(w=1600, h=1000, pill=(300, 600, 300, 92)):
    """A dark page with a light rounded pill holding dark 'text' bars."""
    import cv2
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (40, 52, 56)
    x, y, pw, ph = pill
    r = ph // 2
    cv2.rectangle(img, (x + r, y), (x + pw - r, y + ph - 1), (238, 238, 240), -1)
    cv2.circle(img, (x + r, y + r), r, (238, 238, 240), -1)
    cv2.circle(img, (x + pw - r, y + r), r, (238, 238, 240), -1)
    for k in range(6):                                     # glyph-like dark strokes
        cv2.rectangle(img, (x + 70 + 28 * k, y + 30), (x + 82 + 28 * k, y + 62), (30, 30, 34), -1)
    cv2.rectangle(img, (200, 200), (900, 240), (245, 245, 245), -1)   # a light bar touching nothing: too flat
    return img


class FakeTesseract:
    """``image_to_data``: the page pass returns only a heading; a single-line pass returns the label centred in
    the crop it was given."""

    class Output:
        DICT = "dict"

    def __init__(self, page_lines=()):
        self.page_lines = list(page_lines)
        self.crops = []

    def get_languages(self, config=""):
        return ["eng"]

    @staticmethod
    def _data(words):
        keys = ("text", "conf", "block_num", "par_num", "line_num", "left", "top", "width", "height")
        d = {k: [] for k in keys}
        for i, (text, (x, y, w, h)) in enumerate(words):
            for k, v in zip(keys, (text, "90", i + 1, 1, 1, x, y, w, h)):
                d[k].append(v)
        return d

    def image_to_data(self, img, lang="eng", config="", output_type=None):
        if "--psm 7" in config:
            self.crops.append(img)
            ch, cw = img.shape[:2]
            return self._data([("Începe acum", (cw * 0.25, ch * 0.4, cw * 0.5, ch * 0.2))])
        return self._data([("Premii zilnice garantate", (100, 100, 600, 40))] + self.page_lines)


class TesseractPanelTest(unittest.TestCase):
    def test_light_panels_finds_the_pill_only(self):
        panels = ocr.light_panels(_card())
        self.assertEqual(len(panels), 1)                      # the flat light bar is not a button
        for got, want in zip(panels[0], (300, 600, 300, 92)):
            self.assertLessEqual(abs(got - want), 1)

    def test_panel_text_is_read_and_mapped_back(self):
        for width in (1600, 4000):                            # 4000: _prepare halves the frame first
            with self.subTest(width=width):
                fake = FakeTesseract()
                reader = ocr.TesseractTextReader(module=fake)
                boxes = reader.read(_card(w=width))
                self.assertEqual([b.text for b in boxes], ["Premii zilnice garantate", "Începe acum"])
                x, y, w, h = boxes[1].rect
                cx, cy = x + w / 2, y + h / 2
                self.assertTrue(300 < cx < 600 and 600 < cy < 692, boxes[1].rect)
                crop = fake.crops[0]
                self.assertGreater(float(np.median(crop)), 200)       # light panel, dark text
                self.assertLess(int(crop.min()), 60)
                self.assertTrue((crop[0, 0] > 200).all() and (crop[-1, -1] > 200).all())   # outside painted over

    def test_panel_already_read_is_skipped(self):
        fake = FakeTesseract(page_lines=[("Începe acum", (370, 630, 160, 32))])
        boxes = ocr.TesseractTextReader(module=fake).read(_card())
        self.assertEqual([b.text for b in boxes], ["Premii zilnice garantate", "Începe acum"])
        self.assertEqual(fake.crops, [])

    def test_switch_off(self):
        fake = FakeTesseract()
        boxes = ocr.TesseractTextReader(module=fake, panels=False).read(_card())
        self.assertEqual([b.text for b in boxes], ["Premii zilnice garantate"])
        self.assertEqual(fake.crops, [])


if __name__ == "__main__":
    unittest.main()
