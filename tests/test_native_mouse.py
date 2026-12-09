"""Tests for the guarded left-click API in arena_bot.native.

Quartz and AppKit are fully injected fakes. No real mouse, keyboard, window or
screen API is ever called.
"""
from __future__ import annotations

import math
import sys
import unittest
from decimal import Decimal
from types import SimpleNamespace
from unittest import mock

import numpy as np

from arena_bot.model import Direction
from arena_bot.native import (
    ESCAPE_KEYCODE,
    DesktopIO,
    DryRunIO,
    HeldMouse,
    InvalidPointError,
    NativeError,
    NativePermissionError,
    Rect,
    validate_point,
)

CHROME = "com.google.Chrome"
CHROME_PID = 4242
CHROME_PID_2 = 4343
OTHER_PID = 777
TARGET_WID = 55

LEFT_DOWN, LEFT_UP = 1, 2


def win(pid, x, y, w, h, layer=0, wid=None):
    return {"kCGWindowLayer": layer, "kCGWindowOwnerPID": pid, "kCGWindowNumber": wid,
            "kCGWindowBounds": {"X": x, "Y": y, "Width": w, "Height": h}}


def bounds(x, y, w, h):
    return SimpleNamespace(origin=SimpleNamespace(x=x, y=y), size=SimpleNamespace(width=w, height=h))


class FakeQuartz:
    """Quartz stand-in with keyboard and mouse events. Mouse constants are left
    out on purpose, so DesktopIO has to use its fallback values."""

    kCGWindowListOptionOnScreenOnly = 1
    kCGWindowListExcludeDesktopElements = 16
    kCGNullWindowID = 0
    kCGEventSourceStateHIDSystemState = 1
    kCGEventSourceStatePrivate = -1
    kCGHIDEventTap = 0

    def __init__(self, displays=None, windows=None):
        self.displays = displays or {1: (0, 0, 1440, 900)}
        self.windows = windows if windows is not None else [
            win(OTHER_PID, 0, 0, 1440, 24, layer=25),  # menu-bar-like overlay
            win(CHROME_PID, 100, 100, 800, 600, wid=TARGET_WID),
        ]
        self.post_ok = True
        self.keys_down: set[int] = set()
        self.posted: list[tuple] = []
        self.nil_mouse_kinds: set[int] = set()
        self.fail_post = lambda channel, event: False
        self.after_post = lambda channel, event: None

    # displays
    def CGGetActiveDisplayList(self, maximum, a, b):
        ids = tuple(self.displays)
        return (0, ids, len(ids))

    def CGDisplayBounds(self, did):
        return bounds(*self.displays[did])

    # permissions
    def CGPreflightPostEventAccess(self):
        return self.post_ok

    # events
    def CGEventSourceCreate(self, state):
        return ("source", state)

    def CGPointMake(self, x, y):
        return ("pt", x, y)

    def CGEventCreateMouseEvent(self, source, kind, point, button):
        if kind in self.nil_mouse_kinds:
            return None
        return {"type": "mouse", "source": source, "kind": kind, "point": point, "button": button, "fields": {}}

    def CGEventCreateKeyboardEvent(self, source, keycode, down):
        return {"type": "key", "source": source, "keycode": keycode, "down": down, "flags": 0}

    def CGEventSetIntegerValueField(self, event, field, value):
        event["fields"][field] = value

    def CGEventSetFlags(self, event, flags):
        event["flags"] = flags

    def _post(self, channel, event):
        if self.fail_post(channel, event):
            raise RuntimeError("post failed")
        self.posted.append((channel, event))
        self.after_post(channel, event)

    def CGEventPostToPid(self, pid, event):
        self._post(("pid", pid), event)

    def CGEventPost(self, tap, event):
        self._post(("hid", tap), event)

    def CGEventSourceKeyState(self, state, keycode):
        return keycode in self.keys_down

    def CGWindowListCopyWindowInfo(self, options, wid):
        return list(self.windows)

    # helpers
    def mouse(self):
        """Posted mouse events as (channel, 'down'|'up', x, y)."""
        out = []
        for channel, e in self.posted:
            if e["type"] == "mouse":
                _, x, y = e["point"]
                out.append((channel, "down" if e["kind"] == LEFT_DOWN else "up", x, y))
        return out

    def keys(self):
        return [(channel, e["keycode"], e["down"], e["flags"]) for channel, e in self.posted if e["type"] == "key"]


class _without:
    def __init__(self, inner, *hidden):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_hidden", set(hidden))

    def __getattr__(self, name):
        if name in self._hidden:
            raise AttributeError(name)
        return getattr(self._inner, name)


class FakeApp:
    def __init__(self, bundle, pid):
        self._bundle, self._pid = bundle, pid

    def bundleIdentifier(self):
        return self._bundle

    def processIdentifier(self):
        return self._pid


class FakeAppKit:
    def __init__(self):
        self.front = FakeApp(CHROME, CHROME_PID)
        self.running = [self.front, FakeApp("com.apple.Safari", OTHER_PID)]
        ws = SimpleNamespace(frontmostApplication=lambda: self.front, runningApplications=lambda: self.running)
        self.NSWorkspace = SimpleNamespace(sharedWorkspace=lambda: ws)


def make_io(**kwargs):
    q = kwargs.pop("quartz", None) or FakeQuartz()
    a = kwargs.pop("appkit", None) or FakeAppKit()
    return DesktopIO(quartz=q, appkit=a, platform="darwin", **kwargs), q, a


HID = ("hid", 0)
TO_CHROME = ("pid", CHROME_PID)


# --------------------------------------------------------------------------- validation

class ValidatePointTests(unittest.TestCase):
    screens = [Rect(0, 0, 1440, 900), Rect(-1920, -300, 1920, 1080)]

    def test_accepts_numbers_and_returns_floats(self):
        for x, y in [(10, 20), (10.5, 20.25), (np.int64(3), np.float32(4.5)), (-1920, -300)]:
            with self.subTest(point=(x, y)):
                px, py = validate_point(x, y, self.screens)
                self.assertIs(type(px), float)
                self.assertIs(type(py), float)
                self.assertEqual((px, py), (float(x), float(y)))

    def test_rejects_malformed(self):
        for bad in [True, False, np.bool_(True), "10", None, [1], b"1", 1j, Decimal("1"),
                    math.nan, math.inf, -math.inf, np.float64("nan"), 10 ** 400]:
            with self.subTest(value=bad):
                with self.assertRaises(InvalidPointError):
                    validate_point(bad, 10)
                with self.assertRaises(InvalidPointError):
                    validate_point(10, bad)

    def test_half_open_display_bounds(self):
        self.assertEqual(validate_point(1439.9, 899.9, self.screens), (1439.9, 899.9))
        self.assertEqual(validate_point(-0.5, -300, self.screens), (-0.5, -300.0))
        for bad in [(1440, 10), (10, 900), (5000, 5000), (-1921, 0), (0, -301), (100, 900.0)]:
            with self.subTest(point=bad), self.assertRaises(InvalidPointError):
                validate_point(*bad, self.screens)

    def test_no_displays(self):
        with self.assertRaises(InvalidPointError):
            validate_point(1, 1, [])

    def test_is_value_error(self):
        self.assertTrue(issubclass(InvalidPointError, ValueError))


# --------------------------------------------------------------------------- DesktopIO.click

class ClickDispatchTests(unittest.TestCase):
    def test_defaults(self):
        io, _, _ = make_io()
        self.assertEqual(io.click_mode, "hid")
        self.assertEqual(io.post_mode, "pid")  # keyboard default unchanged
        self.assertIsNone(io.held_mouse)
        self.assertIsNone(io.last_click_result)
        with self.assertRaises(ValueError):
            make_io(click_mode="bogus")

    def test_hid_click_posts_down_up_at_global_point(self):
        io, q, _ = make_io()
        self.assertTrue(io.click(300.5, 400))
        self.assertEqual(q.mouse(), [(HID, "down", 300.5, 400.0), (HID, "up", 300.5, 400.0)])
        for _, e in q.posted:
            self.assertEqual(e["button"], 0)  # kCGMouseButtonLeft fallback
            self.assertEqual(e["source"], ("source", -1))  # private source
            self.assertEqual(e["fields"], {1: 1, 91: TARGET_WID, 92: TARGET_WID})
        self.assertEqual([e["kind"] for _, e in q.posted], [LEFT_DOWN, LEFT_UP])
        self.assertEqual(io.last_click_result, "clicked")
        self.assertIsNone(io.held_mouse)

    def test_negative_global_origin_is_passed_through_unchanged(self):
        q = FakeQuartz(displays={1: (0, 0, 1440, 900), 2: (-1920, -300, 1920, 1080)},
                       windows=[win(CHROME_PID, -1800, -250, 1000, 700, wid=9)])
        io, q, _ = make_io(quartz=q)
        self.assertTrue(io.click(np.int32(-1500), np.float64(-100.25)))
        self.assertEqual(q.mouse(), [(HID, "down", -1500.0, -100.25), (HID, "up", -1500.0, -100.25)])
        self.assertEqual(q.posted[0][1]["fields"][91], 9)

    def test_point_as_tuple_without_cgpointmake(self):
        q = FakeQuartz()
        q.CGPointMake = None
        proxy = _without(q, "CGPointMake")
        io, _, _ = make_io(quartz=proxy)
        self.assertTrue(io.click(200, 200))
        self.assertEqual(q.posted[0][1]["point"], (200.0, 200.0))

    def test_pid_mode_posts_only_to_target_pid(self):
        io, q, _ = make_io(click_mode="pid")
        self.assertTrue(io.click(150, 150))
        self.assertEqual(q.mouse(), [(TO_CHROME, "down", 150.0, 150.0), (TO_CHROME, "up", 150.0, 150.0)])
        self.assertEqual(q.posted[0][1]["fields"][92], TARGET_WID)

    def test_pinned_pid_accepts_only_expected_instance(self):
        io, q, a = make_io(target_pid=CHROME_PID)
        self.assertTrue(io.click(150, 150))
        q.posted.clear()
        a.front = FakeApp(CHROME, CHROME_PID_2)
        q.windows = [win(CHROME_PID_2, 100, 100, 800, 600, wid=77)]
        self.assertFalse(io.click(150, 150))
        self.assertEqual(q.posted, [])
        self.assertEqual(io.last_click_result, "blocked:not-frontmost")

    def test_hold_sleeps_between_down_and_up(self):
        io, q, _ = make_io()
        seen = []
        with mock.patch("arena_bot.native.time.sleep", side_effect=lambda s: seen.append((s, len(q.posted)))):
            self.assertTrue(io.click(150, 150, hold=0.05))
        self.assertEqual(seen, [(0.05, 1)])  # after the down, before the up
        for bad in (-0.1, 0.6, math.nan, True, "0.1"):
            with self.subTest(hold=bad), self.assertRaises(ValueError):
                io.click(150, 150, hold=bad)

    def test_missing_window_info_trusts_frontmost_without_window_fields(self):
        io, q, _ = make_io(quartz=_without(FakeQuartz(), "CGWindowListCopyWindowInfo"))
        self.assertTrue(io.click(10, 10))
        self.assertEqual(io.quartz._inner.posted[0][1]["fields"], {1: 1})


class ClickGuardTests(unittest.TestCase):
    def assertBlocked(self, io, q, reason, point=(150, 150)):
        self.assertFalse(io.click(*point))
        self.assertEqual(q.posted, [])
        self.assertEqual(io.last_click_result, "blocked:" + reason)
        self.assertIsNone(io.held_mouse)

    def test_other_app_frontmost(self):
        io, q, a = make_io()
        a.front = FakeApp("com.apple.Safari", OTHER_PID)
        self.assertBlocked(io, q, "not-frontmost")

    def test_no_frontmost_app(self):
        io, q, a = make_io()
        a.front = None
        self.assertBlocked(io, q, "not-frontmost")

    def test_frontmost_lookup_error(self):
        io, q, a = make_io()

        def boom():
            raise RuntimeError("objc exploded")

        a.NSWorkspace = SimpleNamespace(sharedWorkspace=boom)
        self.assertBlocked(io, q, "focus-error")

    def test_stale_workspace_other_window_on_top(self):
        io, q, _ = make_io()
        q.windows.insert(0, win(OTHER_PID, 0, 0, 1440, 900))
        self.assertBlocked(io, q, "not-frontmost")

    def test_escape_blocks_and_latches(self):
        io, q, _ = make_io()
        q.keys_down.add(ESCAPE_KEYCODE)
        self.assertBlocked(io, q, "emergency")
        q.keys_down.clear()
        self.assertBlocked(io, q, "emergency")  # latched
        io.clear_emergency()
        self.assertTrue(io.click(150, 150))

    def test_missing_accessibility_raises_and_sends_nothing(self):
        io, q, _ = make_io()
        q.post_ok = False
        with self.assertRaises(NativePermissionError) as ctx:
            io.click(150, 150)
        self.assertIn("Accessibility", str(ctx.exception))
        self.assertEqual(q.posted, [])

    def test_unknown_accessibility_with_injected_quartz_is_denied(self):
        io, _, _ = make_io(quartz=_without(FakeQuartz(), "CGPreflightPostEventAccess"))
        with self.assertRaises(NativePermissionError):
            io.click(150, 150)

    def test_overlapping_floating_window_of_other_app_blocks(self):
        io, q, _ = make_io()
        # A floating panel from another app over part of the target window. The
        # strict frontmost check skips non-zero layers, so only the hit-test catches it.
        q.windows.insert(0, win(OTHER_PID, 120, 120, 100, 100, layer=3))
        self.assertTrue(io.frontmost())
        self.assertBlocked(io, q, "point-not-in-target-window", point=(150, 150))
        self.assertTrue(io.click(500, 500))  # uncovered part still works

    def test_overlapping_normal_window_blocks_even_if_not_strict(self):
        io, q, _ = make_io(strict_frontmost=False)
        q.windows.insert(0, win(OTHER_PID, 120, 120, 100, 100))
        self.assertBlocked(io, q, "point-not-in-target-window", point=(150, 150))

    def test_high_layer_overlay_is_ignored(self):
        io, q, _ = make_io()
        q.windows.insert(0, win(OTHER_PID, 0, 0, 1440, 900, layer=20))  # Dock-style full-screen window
        q.windows.insert(0, win(OTHER_PID, 140, 140, 50, 50, layer=25))  # HUD/status overlay
        self.assertTrue(io.click(150, 150))

    def test_tiny_windows_ignored(self):
        io, q, _ = make_io()
        q.windows.insert(0, win(OTHER_PID, 149, 149, 1, 1))
        self.assertTrue(io.click(149.5, 149.5))

    def test_point_on_desktop_outside_target_window(self):
        io, q, _ = make_io()
        self.assertBlocked(io, q, "point-not-in-target-window", point=(50, 800))

    def test_empty_window_list_refuses(self):
        io, q, _ = make_io(strict_frontmost=False)
        q.windows = []
        self.assertBlocked(io, q, "point-not-in-target-window")

    def test_window_info_error_refuses(self):
        io, q, _ = make_io(strict_frontmost=False)

        def boom(options, wid):
            raise RuntimeError("window server")

        q.CGWindowListCopyWindowInfo = boom
        self.assertBlocked(io, q, "window-info-error")


class ClickValidationTests(unittest.TestCase):
    def test_malformed_coordinates_raise_without_os_access(self):
        io = DesktopIO(platform="linux")  # any OS access would raise NativeUnavailableError
        for bad in [(True, 1), (1, None), ("1", 1), (math.nan, 1), (1, math.inf), (1j, 1), (Decimal(1), 1)]:
            with self.subTest(point=bad), self.assertRaises(InvalidPointError):
                io.click(*bad)

    def test_outside_displays_raise_and_send_nothing(self):
        q = FakeQuartz(displays={1: (0, 0, 1440, 900), 2: (1600, 0, 800, 600)},
                       windows=[win(CHROME_PID, -5000, -5000, 10000, 10000, wid=1)])
        io, q, _ = make_io(quartz=q)
        for bad in [(1440, 10), (1500, 10), (-1, 10), (10, 900), (5000, 5000), (2400, 0)]:
            with self.subTest(point=bad), self.assertRaises(InvalidPointError):
                io.click(*bad)
        self.assertEqual(q.posted, [])
        self.assertTrue(io.click(1600, 0))  # second display, inclusive top-left corner

    def test_no_active_displays(self):
        io, q, _ = make_io(quartz=FakeQuartz(displays={}))
        q.displays = {}
        with self.assertRaises(InvalidPointError):
            io.click(1, 1)
        self.assertEqual(q.posted, [])


class ClickFailureTests(unittest.TestCase):
    def test_nil_mouse_down_sends_nothing(self):
        io, q, _ = make_io()
        q.nil_mouse_kinds = {LEFT_DOWN}
        with self.assertRaises(NativeError):
            io.click(150, 150)
        self.assertEqual(q.posted, [])
        self.assertIsNone(io.held_mouse)

    def test_nil_mouse_up_detected_before_down_is_sent(self):
        io, q, _ = make_io()
        q.nil_mouse_kinds = {LEFT_UP}
        with self.assertRaises(NativeError):
            io.click(150, 150)
        self.assertEqual(q.posted, [])
        self.assertIsNone(io.held_mouse)

    def test_failed_mouse_up_is_tracked_and_retried_to_target(self):
        io, q, _ = make_io()
        q.fail_post = lambda ch, e: e["type"] == "mouse" and e["kind"] == LEFT_UP
        with self.assertRaises(RuntimeError):
            io.click(150, 160)
        self.assertEqual(io.held_mouse, HeldMouse(150.0, 160.0, CHROME_PID, "hid", TARGET_WID))
        q.fail_post = lambda ch, e: False
        io.release_all()
        self.assertEqual(q.mouse()[-1], (HID, "up", 150.0, 160.0))
        self.assertIsNone(io.held_mouse)
        n = len(q.posted)
        io.release_all()  # idempotent
        self.assertEqual(len(q.posted), n)

    def test_release_after_focus_loss_goes_only_to_original_pid(self):
        io, q, a = make_io()
        q.fail_post = lambda ch, e: e["type"] == "mouse" and e["kind"] == LEFT_UP
        with self.assertRaises(RuntimeError):
            io.click(150, 150)
        q.fail_post = lambda ch, e: False
        a.front = FakeApp("com.apple.Terminal", OTHER_PID)
        q.windows.insert(0, win(OTHER_PID, 0, 0, 1440, 900))
        io.release_all()
        self.assertEqual(q.mouse(), [(HID, "down", 150.0, 150.0), (TO_CHROME, "up", 150.0, 150.0)])
        self.assertIsNone(io.held_mouse)

    def test_release_all_never_raises_on_mouse(self):
        io, q, _ = make_io()
        q.fail_post = lambda ch, e: e["type"] == "mouse" and e["kind"] == LEFT_UP
        with self.assertRaises(RuntimeError):
            io.click(150, 150)
        io.release_all()  # fails again, swallowed
        self.assertIsNone(io.held_mouse)
        q.nil_mouse_kinds = {LEFT_UP}
        io._held_mouse = HeldMouse(1.0, 1.0, CHROME_PID, "hid", None)
        io.release_all()  # nil up event, swallowed
        self.assertIsNone(io.held_mouse)

    def test_next_click_first_releases_stuck_button(self):
        io, q, _ = make_io()
        q.fail_post = lambda ch, e: e["type"] == "mouse" and e["kind"] == LEFT_UP
        with self.assertRaises(RuntimeError):
            io.click(150, 150)
        q.fail_post = lambda ch, e: False
        self.assertTrue(io.click(300, 300))
        self.assertEqual(q.mouse(), [(HID, "down", 150.0, 150.0), (HID, "up", 150.0, 150.0),
                                     (HID, "down", 300.0, 300.0), (HID, "up", 300.0, 300.0)])

    def test_failed_down_post_holds_nothing(self):
        io, q, _ = make_io()
        q.fail_post = lambda ch, e: e["type"] == "mouse" and e["kind"] == LEFT_DOWN
        with self.assertRaises(RuntimeError):
            io.click(150, 150)
        self.assertIsNone(io.held_mouse)

    def _switch_after_down(self, q, change):
        def after(channel, event):
            if event["type"] == "mouse" and event["kind"] == LEFT_DOWN:
                change()
        q.after_post = after

    def test_focus_lost_between_down_and_up_reroutes_up_to_original_pid(self):
        io, q, a = make_io()

        def change():
            a.front = FakeApp("com.apple.Safari", OTHER_PID)
            q.windows.insert(0, win(OTHER_PID, 0, 0, 1440, 900))

        self._switch_after_down(q, change)
        self.assertFalse(io.click(150, 150))
        self.assertEqual(q.mouse(), [(HID, "down", 150.0, 150.0), (TO_CHROME, "up", 150.0, 150.0)])
        self.assertEqual(io.last_click_result, "aborted:not-frontmost")
        self.assertIsNone(io.held_mouse)

    def test_pinned_instance_swap_mid_click_reroutes_up(self):
        io, q, a = make_io(target_pid=CHROME_PID)

        def change():
            a.front = FakeApp(CHROME, CHROME_PID_2)
            q.windows.insert(0, win(CHROME_PID_2, 0, 0, 1440, 900))

        self._switch_after_down(q, change)
        self.assertFalse(io.click(150, 150))
        self.assertEqual(q.mouse()[-1], (TO_CHROME, "up", 150.0, 150.0))
        self.assertNotIn(("pid", CHROME_PID_2), [ch for ch, *_ in q.mouse()])

    def test_window_covering_point_mid_click_reroutes_up(self):
        io, q, _ = make_io()
        self._switch_after_down(q, lambda: q.windows.insert(0, win(OTHER_PID, 140, 140, 30, 30, layer=3)))
        self.assertFalse(io.click(150, 150))
        self.assertEqual(q.mouse()[-1], (TO_CHROME, "up", 150.0, 150.0))
        self.assertEqual(io.last_click_result, "aborted:point-not-in-target-window")

    def test_display_removed_mid_click_reroutes_up(self):
        q = FakeQuartz(displays={1: (0, 0, 1440, 900), 2: (-1920, 0, 1920, 1080)},
                       windows=[win(CHROME_PID, -1800, 100, 800, 600, wid=3)])
        io, q, _ = make_io(quartz=q)
        self._switch_after_down(q, lambda: q.displays.pop(2))
        self.assertFalse(io.click(-1500, 200))
        self.assertEqual(q.mouse()[-1], (TO_CHROME, "up", -1500.0, 200.0))
        self.assertEqual(io.last_click_result, "aborted:point-off-display")

    def test_escape_mid_click_still_completes_release(self):
        io, q, _ = make_io()
        self._switch_after_down(q, lambda: q.keys_down.add(ESCAPE_KEYCODE))
        self.assertTrue(io.click(150, 150))
        self.assertEqual(q.mouse()[-1], (HID, "up", 150.0, 150.0))
        self.assertIsNone(io.held_mouse)
        self.assertFalse(io.click(150, 150))  # now latched
        self.assertEqual(io.last_click_result, "blocked:emergency")


class KeyboardUnchangedTests(unittest.TestCase):
    def test_tap_after_click_is_unchanged(self):
        io, q, _ = make_io()
        self.assertTrue(io.click(150, 150))
        self.assertTrue(io.tap(Direction.UP))
        self.assertEqual(q.keys(), [(TO_CHROME, 126, True, 0x00A00000), (TO_CHROME, 126, False, 0x00A00000)])
        self.assertEqual(io.held_keys, frozenset())

    def test_release_all_releases_key_and_mouse(self):
        io, q, _ = make_io()
        q.fail_post = lambda ch, e: (e["type"] == "key" and not e["down"]) or (e["type"] == "mouse" and e["kind"] == LEFT_UP)
        with self.assertRaises(RuntimeError):
            io.tap(Direction.LEFT)
        with self.assertRaises(RuntimeError):
            io.click(150, 150)
        self.assertEqual(io.held_keys, frozenset({123}))
        self.assertIsNotNone(io.held_mouse)
        q.fail_post = lambda ch, e: False
        io.release_all()
        self.assertEqual(q.keys()[-1], (TO_CHROME, 123, False, 0x00A00000))
        self.assertEqual(q.mouse()[-1], (HID, "up", 150.0, 150.0))
        self.assertEqual(io.held_keys, frozenset())
        self.assertIsNone(io.held_mouse)

    def test_context_manager_releases_mouse(self):
        q = FakeQuartz()
        q.fail_post = lambda ch, e: e["type"] == "mouse" and e["kind"] == LEFT_UP
        with self.assertRaises(RuntimeError):
            with DesktopIO(quartz=q, appkit=FakeAppKit(), platform="darwin") as io:
                io.click(150, 150)
        self.assertIsNone(io.held_mouse)


# --------------------------------------------------------------------------- DryRunIO.click

class DryRunClickTests(unittest.TestCase):
    def test_never_touches_os_apis(self):
        with mock.patch.dict(sys.modules, {"Quartz": None, "AppKit": None, "ScreenCaptureKit": None}):
            io = DryRunIO()
            self.assertTrue(io.click(10, 20))
            io.release_all()

    def test_records_clicks_separately_from_keys(self):
        io = DryRunIO(screens=[Rect(0, 0, 1440, 900), Rect(-1920, -300, 1920, 1080)])
        self.assertTrue(io.tap(Direction.UP))
        self.assertTrue(io.click(np.int64(100), 200.5))
        self.assertTrue(io.click(-1500, -100))
        self.assertEqual(io.clicks, [(100.0, 200.5), (-1500.0, -100.0)])
        self.assertEqual(io.mouse_events, [("down", 100.0, 200.5), ("up", 100.0, 200.5),
                                           ("down", -1500.0, -100.0), ("up", -1500.0, -100.0)])
        self.assertEqual(io.events, [("down", Direction.UP), ("up", Direction.UP)])
        self.assertEqual(io.taps, [Direction.UP])
        self.assertEqual(io.last_click_result, "clicked")

    def test_guards(self):
        io = DryRunIO(is_frontmost=False)
        self.assertFalse(io.click(10, 10))
        self.assertEqual(io.last_click_result, "blocked:not-frontmost")
        io.is_frontmost = True
        io.perms["accessibility"] = False
        with self.assertRaises(NativePermissionError):
            io.click(10, 10)
        io.perms["accessibility"] = True
        io.escape_down = True
        self.assertFalse(io.click(10, 10))
        io.escape_down = False
        self.assertFalse(io.click(10, 10))  # latched
        io.clear_emergency()
        io.target_window = Rect(100, 100, 50, 50)
        self.assertFalse(io.click(10, 10))
        self.assertEqual(io.last_click_result, "blocked:point-not-in-target-window")
        self.assertTrue(io.click(120, 120))
        self.assertEqual(io.clicks, [(120.0, 120.0)])
        self.assertEqual(io.mouse_events, [("down", 120.0, 120.0), ("up", 120.0, 120.0)])

    def test_point_validation(self):
        io = DryRunIO(screens=[Rect(0, 0, 100, 100)])
        for bad in [(True, 1), (1, "1"), (math.nan, 1), (100, 5), (-1, 5), (5, 1e9)]:
            with self.subTest(point=bad), self.assertRaises(InvalidPointError):
                io.click(*bad)
        with self.assertRaises(ValueError):
            io.click(5, 5, hold=-1)
        self.assertEqual(io.mouse_events, [])

    def test_release_cleanup_of_held_mouse(self):
        io = DryRunIO()
        io.press(Direction.LEFT)
        io.press_mouse(30, 40)
        self.assertEqual(io.held_mouse, (30.0, 40.0))
        with io:
            pass
        self.assertIsNone(io.held_mouse)
        self.assertEqual(io.mouse_events, [("down", 30.0, 40.0), ("up", 30.0, 40.0)])
        self.assertEqual(io.events, [("down", Direction.LEFT), ("up", Direction.LEFT)])
        self.assertEqual(io.released, 1)


if __name__ == "__main__":
    unittest.main()
