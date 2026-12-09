"""Read-only checks of the real OS bindings, for CI runners (set ARENA_LIVE_PLATFORM_TESTS=1).

They enumerate windows and displays, capture a small screen region and read the keyboard state. They never
send a key or a click. Skipped everywhere else, including normal local runs.
"""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

LIVE = os.environ.get("ARENA_LIVE_PLATFORM_TESTS") == "1"


def _text_image(text: str) -> np.ndarray:
    import cv2
    img = np.full((160, 900, 3), 255, np.uint8)
    cv2.putText(img, text, (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 0, 0), 6, cv2.LINE_AA)
    return img


@unittest.skipUnless(LIVE and sys.platform == "win32", "live Windows checks (CI)")
class WindowsLiveTest(unittest.TestCase):
    def test_win32_bindings(self):
        from arena_bot.platform import windows as win
        api = win.Win32Api()
        self.assertTrue(win.ensure_dpi_awareness(api))
        mons = api.monitors()
        print("monitors", mons, "scale", [api.monitor_dpi_scale(*m) for m in mons])
        self.assertTrue(mons)
        handles = api.top_level_windows()
        self.assertIsInstance(handles, list)
        self.assertTrue(api.process_name(api.current_pid()).endswith(".exe"))
        print("foreground", api.foreground(), "integrity", hex(api.integrity_level(None) or 0))
        self.assertFalse(api.key_down_now(win.VK_ESCAPE))
        self.assertIn(api.client_area_animation(), (True, False, None))

    def test_backend_read_only(self):
        from arena_bot.platform import create_io
        io = create_io()
        self.assertEqual(io.platform_name, "windows")
        displays = io.displays()
        self.assertTrue(displays)
        listed = io.windows()
        print("windows", [(w.owner, w.wm_class, w.layer) for w in listed[:10]])
        self.assertIsInstance(io.frontmost(), bool)
        self.assertIn("accessibility", io.permissions())
        d = displays[0]
        frame = io.capture((int(d.x), int(d.y), 64, 48))
        self.assertEqual(frame.shape, (48, 64, 3))
        native = io.capture((int(d.x), int(d.y), 64, 48), native=True)
        self.assertGreaterEqual(native.shape[0], 48)
        self.assertFalse(io.emergency_pressed())

    def test_keep_awake(self):
        from arena_bot import platform as plat
        token = plat.begin_activity("test")
        self.assertIsNotNone(token)
        plat.end_activity(token)

    def test_windows_ocr(self):
        from arena_bot.platform.ocr import WindowsTextReader
        reader = WindowsTextReader()
        if not reader.available():
            self.skipTest("no Windows OCR recognizer on this runner")
        boxes = reader.read(_text_image("SCOR 42"))
        print("ocr", [(b.text, b.rect) for b in boxes])
        self.assertIn("42", " ".join(b.text for b in boxes))


@unittest.skipUnless(LIVE and sys.platform.startswith("linux") and os.environ.get("DISPLAY"), "live X11 checks (CI, Xvfb)")
class X11LiveTest(unittest.TestCase):
    def test_xlib_bindings(self):
        from arena_bot.platform.linux import XlibApi
        api = XlibApi()
        self.assertTrue(api.monitors())
        self.assertIsInstance(api.stacking(), list)
        self.assertIsInstance(api.active_window(), int)
        self.assertTrue(api.has_xtest)
        self.assertFalse(api.key_pressed("Escape"))
        self.assertGreater(api.keycode("Up"), 0)

    def test_backend_read_only(self):
        from arena_bot.platform import create_io
        io = create_io()
        self.assertEqual(io.platform_name, "x11")
        d = io.displays()[0]
        frame = io.capture((int(d.x), int(d.y), 64, 48))
        self.assertEqual(frame.shape, (48, 64, 3))
        self.assertFalse(io.frontmost())          # no browser on the CI display
        self.assertTrue(io.permissions()["accessibility"])

    def test_tesseract(self):
        from arena_bot.platform.ocr import TesseractTextReader
        reader = TesseractTextReader()
        if not reader.available():
            self.skipTest("tesseract not installed")
        boxes = reader.read(_text_image("SCOR 42"))
        print("ocr", [(b.text, b.rect) for b in boxes])
        self.assertIn("42", " ".join(b.text for b in boxes))


if __name__ == "__main__":
    unittest.main()
