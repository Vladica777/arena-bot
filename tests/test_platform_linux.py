"""Linux X11 backend against a fake Xlib API, and the Wayland detection (runs on any OS)."""
from __future__ import annotations

import os
import time
import unittest
from unittest import mock

import numpy as np

from arena_bot.model import Direction
from arena_bot.platform import linux
from arena_bot.platform.base import InvalidPointError, NativePermissionError, NativeUnavailableError, Rect

CHROME, OTHER = 1000, 2000


def xwin(wid, pid, x, y, w, h, cls="Google-chrome", instance="google-chrome", title="", states=(), types=(),
         viewable=True, desktop=0):
    return {"id": wid, "viewable": viewable, "x": x, "y": y, "width": w, "height": h, "states": list(states),
            "types": list(types), "pid": pid, "desktop": desktop, "title": title, "instance": instance, "class": cls}


class FakeXlib:
    def __init__(self):
        self.wins = {  # front to back via self.order
            1: xwin(1, OTHER, 0, 0, 1920, 32, cls="Gnome-shell", types=["_NET_WM_WINDOW_TYPE_DOCK"]),
            2: xwin(2, CHROME, 100, 100, 1200, 900, title="Game - Google Chrome"),
            3: xwin(3, OTHER, 50, 50, 800, 600, cls="Gedit", instance="gedit"),
            4: xwin(4, OTHER, 0, 0, 1920, 1080, cls="Desktop", types=["_NET_WM_WINDOW_TYPE_DESKTOP"]),
        }
        self.order = [1, 2, 3, 4]
        self.active = 2
        self.has_xtest = True
        self.dpi = None
        self.keys = []
        self.mouse = []
        self.pressed = set()
        self.activated = []

    def monitors(self):
        return [(0, 0, 1920, 1080), (1920, 0, 1280, 1024)]

    def xft_dpi(self):
        return self.dpi

    def active_window(self):
        return self.active

    def stacking(self):
        return list(self.order)

    def current_desktop(self):
        return 0

    def window(self, wid):
        return self.wins.get(wid)

    def activate(self, wid):
        self.activated.append(wid)
        self.active = wid
        return True

    def fake_keys(self, events):
        self.keys.append(list(events))

    def fake_mouse(self, x, y, down):
        self.mouse.append((x, y, down))

    def key_pressed(self, name):
        return name in self.pressed


COMMS = {CHROME: "chrome", OTHER: "gedit"}


class FakeGrabber:
    def grab(self, x, y, w, h):
        return np.full((h, w, 3), 7, np.uint8)


def make(**kw):
    api = kw.pop("api", None) or FakeXlib()
    with mock.patch.dict(os.environ, {"ARENA_BROWSERS": "", "ARENA_NATIVE_DPR": "", "ARENA_DISPLAY_SCALE": ""}):
        io = linux.X11DesktopIO(api=api, comm=lambda pid: COMMS.get(pid, ""), grabber=FakeGrabber(), **kw)
    return io, api


def wait_for(cond, timeout=2.0):
    """Poll ``cond`` until it is true (timer threads can run late on a busy machine)."""
    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        time.sleep(0.01)
    return cond()


class SessionTest(unittest.TestCase):
    def test_session_type(self):
        self.assertEqual(linux.session_type({"DISPLAY": ":0"}), "x11")
        self.assertEqual(linux.session_type({"DISPLAY": ":0", "XDG_SESSION_TYPE": "wayland"}), "wayland")
        self.assertEqual(linux.session_type({"WAYLAND_DISPLAY": "wayland-0"}), "wayland")
        self.assertEqual(linux.session_type({"WAYLAND_DISPLAY": "w", "DISPLAY": ":0", "ARENA_FORCE_X11": "1"}), "x11")
        self.assertEqual(linux.session_type({"WAYLAND_DISPLAY": "w", "ARENA_FORCE_X11": "1"}), "wayland")
        self.assertEqual(linux.session_type({}), "none")

    def test_wayland_message(self):
        with mock.patch.object(linux.shutil, "which", return_value=None):
            with self.assertRaises(NativeUnavailableError) as cm:
                linux.WaylandUnavailableIO()
        text = str(cm.exception)
        self.assertIn("X11", text)
        self.assertIn("--ozone-platform=x11", text)
        self.assertNotIn("ydotool", text)
        with mock.patch.object(linux.shutil, "which", return_value="/usr/bin/ydotool"):
            self.assertIn("ydotool is installed", linux.wayland_help())


class X11FocusTest(unittest.TestCase):
    def test_chrome_in_front(self):
        io, api = make()
        self.assertTrue(io.frontmost())
        self.assertEqual(io.frontmost_target_pid(), CHROME)
        listed = io.windows()
        self.assertEqual([w.window_id for w in listed], [1, 2, 3])          # desktop window dropped
        self.assertEqual(listed[0].layer, linux.LAYER_DOCK)
        self.assertEqual(listed[1].owner, "chrome")
        self.assertEqual(listed[1].bounds, Rect(100, 100, 1200, 900))

    def test_other_window_in_front(self):
        io, api = make()
        api.active = 3
        self.assertFalse(io.frontmost())
        api.order = [1, 3, 2, 4]
        api.active = 2
        self.assertFalse(io.frontmost())                                    # strict: gedit covers Chrome

    def test_web_app_and_chromium_classes(self):
        io, api = make()
        api.wins[2] = xwin(2, CHROME, 100, 100, 1200, 900, cls="Google-chrome", instance="crx_gfidloofeaphmbopmmcoabhhbkakcdje")
        self.assertTrue(io.frontmost())
        api.wins[2] = xwin(2, CHROME, 100, 100, 1200, 900, cls="Chromium-browser", instance="chromium-browser")
        self.assertTrue(io.frontmost())
        api.wins[2] = xwin(2, CHROME, 100, 100, 1200, 900, cls="Google-chrome-beta")
        self.assertTrue(io.frontmost())
        api.wins[2] = xwin(2, CHROME, 100, 100, 1200, 900, cls="Firefox", instance="Navigator")
        self.assertFalse(io.frontmost())

    def test_hidden_above_and_other_desktop_windows(self):
        io, api = make()
        api.wins[5] = xwin(5, OTHER, 0, 0, 1920, 1080, cls="Gedit", states=["_NET_WM_STATE_HIDDEN"])
        api.wins[6] = xwin(6, OTHER, 0, 0, 1920, 1080, cls="Gedit", desktop=1)
        api.wins[7] = xwin(7, OTHER, 0, 0, 300, 300, cls="Clock", states=["_NET_WM_STATE_ABOVE"])
        api.wins[8] = xwin(8, OTHER, 0, 0, 1920, 1080, cls="Gedit", viewable=False)
        api.order = [7, 5, 6, 8, 1, 2, 3, 4]
        self.assertTrue(io.frontmost())
        self.assertEqual([w.window_id for w in io.windows()][:2], [7, 1])

    def test_find_target_window_and_focus(self):
        io, api = make()
        api.wins[9] = xwin(9, CHROME, 400, 400, 200, 40)                     # bubble
        api.order = [1, 9, 2, 3, 4]
        self.assertEqual(io.find_target_window(), (2, (100, 100, 1200, 900)))
        api.active = 3
        api.order = [1, 3, 2, 4]
        self.assertIsNone(io.find_target_window())
        self.assertTrue(io.focus_target())
        self.assertEqual(api.activated, [2])


class X11InputTest(unittest.TestCase):
    def test_tap(self):
        io, api = make()
        self.assertTrue(io.tap(Direction.UP))
        self.assertEqual(api.keys, [[("Up", True), ("Up", False)]])

    def test_tap_hold(self):
        io, api = make()
        self.assertTrue(io.tap(Direction.LEFT, hold=0.05))
        self.assertEqual(api.keys, [[("Left", True)]])
        io.tap(Direction.DOWN, hold=0.05)                      # releases the held key first, one XTEST batch
        self.assertEqual(api.keys[1], [("Left", False), ("Down", True)])
        self.assertTrue(wait_for(lambda: len(api.keys) == 3))
        self.assertEqual(api.keys[-1], [("Down", False)])
        self.assertEqual(io.held_keys, frozenset())

    def test_maze_tap_unchanged_after_a_hold(self):
        io, api = make()
        io.tap(Direction.UP, hold=0.2)
        io.tap(Direction.RIGHT)
        self.assertEqual(api.keys[1], [("Up", False), ("Right", True), ("Right", False)])
        time.sleep(0.25)
        self.assertEqual(len(api.keys), 2)                     # no late key-up for the released hold

    def test_tap_refused(self):
        io, api = make()
        api.active = 3
        self.assertFalse(io.tap(Direction.UP))
        api.active = 2
        api.pressed.add("Escape")
        self.assertFalse(io.tap(Direction.UP))
        self.assertEqual(api.keys, [])

    def test_no_xtest(self):
        io, api = make()
        api.has_xtest = False
        self.assertFalse(io.permissions()["accessibility"])
        with self.assertRaises(NativePermissionError):
            io.tap(Direction.LEFT)

    def test_click_hits_top_window_at_point(self):
        io, api = make()
        self.assertTrue(io.click(700.2, 650.7))
        self.assertEqual(api.mouse, [(700, 651, True), (700, 651, False)])
        api.mouse.clear()
        self.assertFalse(io.click(60, 60))                                   # top window there is not Chrome
        self.assertEqual(io.last_click_result, "blocked:point-not-in-target-window")
        self.assertEqual(api.mouse, [])
        with self.assertRaises(InvalidPointError):
            io.click(5000, 5000)


class X11CaptureTest(unittest.TestCase):
    def test_scale_from_xft_dpi(self):
        io, api = make()
        self.assertEqual(io.display_scale(), 1.0)
        self.assertEqual(io.capture((0, 0, 100, 50), native=True).shape, (100, 200, 3))
        api.dpi = 192.0
        self.assertEqual(io.display_scale(), 2.0)
        self.assertEqual(io.capture((0, 0, 100, 50), native=True).shape, (50, 100, 3))
        with mock.patch.dict(os.environ, {"ARENA_DISPLAY_SCALE": "1.25"}):
            self.assertEqual(io.display_scale(), 1.25)

    def test_displays(self):
        io, api = make()
        self.assertEqual(io.displays(), [Rect(0, 0, 1920, 1080), Rect(1920, 0, 1280, 1024)])
        self.assertEqual(io.capture((1920, 0, 64, 32)).shape, (32, 64, 3))


if __name__ == "__main__":
    unittest.main()


class XlibWrapperTest(unittest.TestCase):
    """XlibApi's own decoding, with python-xlib objects faked (python-xlib itself is not needed)."""

    def make_api(self):
        X = mock.Mock(AnyPropertyType=0, IsViewable=2, CurrentTime=0, SubstructureRedirectMask=1,
                      SubstructureNotifyMask=2)
        atoms = {}

        def intern(name):
            return atoms.setdefault(name, len(atoms) + 1)

        props = {}

        class Win:
            def __init__(self, wid):
                self.id = wid

            def get_full_property(self, atom, kind):
                value = props.get((self.id, atom))
                return None if value is None else mock.Mock(value=value)

            def get_attributes(self):
                return mock.Mock(map_state=2)

            def get_geometry(self):
                return mock.Mock(width=640, height=480)

            def get_wm_class(self):
                return ("crx_abc", "Google-chrome")

        root = Win(0)
        root.translate_coords = lambda w, x, y: mock.Mock(x=33 + w.id, y=44)
        d = mock.Mock()
        d.intern_atom.side_effect = intern
        d.create_resource_object.side_effect = lambda kind, wid: Win(wid)
        d.get_atom_name.side_effect = lambda a: next(k for k, v in atoms.items() if v == a)
        api = linux.XlibApi.__new__(linux.XlibApi)
        api.d, api.root, api.X = d, root, X
        api._lock = __import__("threading").RLock()
        api._atoms, api._atom_names, api._keycodes = {}, {}, {}
        api.has_xtest, api.has_randr = True, False
        return api, props, intern

    def test_window_and_stacking(self):
        api, props, atom = self.make_api()
        props[(0, atom("_NET_CLIENT_LIST_STACKING"))] = [5, 6, 7]                 # bottom to top
        props[(0, atom("_NET_ACTIVE_WINDOW"))] = [7]
        props[(0, atom("RESOURCE_MANAGER"))] = b"Xft.antialias:\t1\nXft.dpi:\t144\n"
        props[(7, atom("_NET_WM_PID"))] = [4242]
        props[(7, atom("_NET_WM_NAME"))] = "IQOS CLUB".encode()
        props[(7, atom("_NET_WM_STATE"))] = [atom("_NET_WM_STATE_FOCUSED")]
        self.assertEqual(api.stacking(), [7, 6, 5])
        self.assertEqual(api.active_window(), 7)
        self.assertEqual(api.xft_dpi(), 144.0)
        w = api.window(7)
        self.assertEqual((w["x"], w["y"], w["width"], w["height"]), (40, 44, 640, 480))
        self.assertEqual((w["pid"], w["title"], w["instance"], w["class"]), (4242, "IQOS CLUB", "crx_abc", "Google-chrome"))
        self.assertEqual(w["states"], ["_NET_WM_STATE_FOCUSED"])
        self.assertTrue(w["viewable"])
        g = api.root
        g.get_geometry = lambda: mock.Mock(width=2560, height=1440)
        self.assertEqual(api.monitors(), [(0, 0, 2560, 1440)])
