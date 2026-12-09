"""macOS desktop capture and guarded arrow-key input.

Two implementations share one interface:

* :class:`DesktopIO` uses PyObjC (``Quartz`` + ``AppKit``) to grab a screen
  region and to post arrow-key events, but only while the target app
  (Chrome by default) is frontmost. an installed Chrome web app (PWA, e.g. "IQOS CLUB") runs in its
  own app shim process (bundle id ``com.google.Chrome.app.<id>``, executable ``app_mode_loader`` in
  "Chrome Apps"); macOS reports the SHIM as frontmost and the shim owns the PWA window. The shim counts as
  the target too (see :func:`is_chrome_app_shim`).
* :class:`DryRunIO` records the same calls in memory and never touches an OS
  API. Use it for tests and headless runs.

PyObjC is imported lazily, and the modules can be injected
(``DesktopIO(quartz=..., appkit=...)``). That means this file imports cleanly
on Linux CI. Only the methods that really need the OS raise
:class:`NativeUnavailableError` there.

Coordinates: an ROI is ``(x, y, width, height)`` in *logical desktop points*,
in the global Quartz space. The origin is the top-left of the main display,
y grows downward, and displays to the left of or above the main display have
negative coordinates. On a Retina display Quartz returns about 2x as many
pixels. By default :meth:`DesktopIO.capture` resamples back to
``height x width`` so that one output pixel equals one logical point.
Pass ``native=True`` to keep the full pixel resolution.

This module does not run subprocesses, AppleScript or shell commands. It does
not move windows, steal focus or otherwise manipulate UI. The only pointer
input is :meth:`DesktopIO.click`: one guarded left click (down + up) at an
explicit global logical point. It never clicks "wherever the pointer is".

Mouse delivery decision (``click_mode``):

* ``"hid"`` (default for clicks) posts the click to ``kCGHIDEventTap``. The
  WindowServer hit-tests it like hardware input, so web content (Chrome,
  QtWebEngine) receives a normal mousedown/mouseup/click at that point. The
  visible cursor moves to the point and stays there.
* ``"pid"`` uses ``CGEventPostToPid``. That skips WindowServer hit-testing:
  AppKit works out the target window only from the event's window-number
  fields, which we fill in from the hit-test window. This is NOT a reliable
  way to press a webview button. Chromium and QtWebEngine often drop or
  misroute such events, so it is opt-in and must be checked on a local
  fixture before anyone relies on it.

In both modes the guards (Escape, Accessibility, frontmost target and PID pin,
point on a display and inside a target-owned window) run right before the
mouse-down. After the down they run again, before the up. If the target lost
focus or the point between those two moments, the mouse-up goes only to the
original PID (``CGEventPostToPid``). That way neither half of the click can
reach another app.
"""
from __future__ import annotations

import math
import numbers
import operator
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Protocol, Sequence

import numpy as np

from .model import Direction

__all__ = [
    "ARROW_KEYCODES",
    "ESCAPE_KEYCODE",
    "DesktopIO",
    "DryRunIO",
    "HeldMouse",
    "InvalidPointError",
    "InvalidROIError",
    "NativeError",
    "NativeIO",
    "NativePermissionError",
    "NativeUnavailableError",
    "Rect",
    "validate_point",
    "validate_roi",
]

ROI = tuple[int, int, int, int]

# macOS virtual key codes (HIToolbox/Events.h).
ARROW_KEYCODES: dict[Direction, int] = {
    Direction.LEFT: 123,
    Direction.RIGHT: 124,
    Direction.DOWN: 125,
    Direction.UP: 126,
}
ESCAPE_KEYCODE = 53

# Hardware arrow-key events carry these flags; we copy them so synthetic
# events look like real ones to the browser.
_FLAG_NUMERIC_PAD = 0x00200000  # kCGEventFlagMaskNumericPad
_FLAG_SECONDARY_FN = 0x00800000  # kCGEventFlagMaskSecondaryFn
_ARROW_FLAGS = _FLAG_NUMERIC_PAD | _FLAG_SECONDARY_FN

# Fallback values for Quartz constants, used if an injected/fake module lacks them.
_QUARTZ_DEFAULTS: dict[str, int] = {
    "kCGWindowListOptionOnScreenOnly": 1 << 0,
    "kCGWindowListExcludeDesktopElements": 1 << 4,
    "kCGNullWindowID": 0,
    "kCGWindowImageDefault": 0,
    "kCGWindowImageBestResolution": 1 << 3,
    "kCGWindowImageNominalResolution": 1 << 4,
    "kCGEventSourceStateHIDSystemState": 1,
    "kCGEventSourceStatePrivate": -1,
    "kCGHIDEventTap": 0,
    # Mouse (CGEventTypes.h).
    "kCGEventLeftMouseDown": 1,
    "kCGEventLeftMouseUp": 2,
    "kCGMouseButtonLeft": 0,
    "kCGMouseEventClickState": 1,
    "kCGMouseEventWindowUnderMousePointer": 91,
    "kCGMouseEventWindowUnderMousePointerThatCanHandleThisEvent": 92,
}

_MAX_ROI_SIDE = 16384  # Larger than any display; catches unit mix-ups.
_MAX_CLICK_HOLD = 0.5  # Seconds between mouse-down and mouse-up, at most.
# Windows at these layers can catch a click aimed at the target: normal (0),
# floating (3), modal panels (8), utility (19). Layers from 20 up (Dock, menu
# bar, status items, cursor, our own HUD) are skipped, as _top_window_owned_by
# also does. The Dock in particular keeps an invisible full-screen window that
# would otherwise make every point look covered.
_CLICK_BLOCKING_LAYERS = range(0, 20)

_ACCESSIBILITY_HELP = (
    "macOS denied permission to post keyboard/mouse events. Open System Settings > "
    "Privacy & Security > Accessibility, enable the app that runs this Python "
    "process (Terminal, iTerm, your IDE, or the bundled app), then fully quit "
    "and relaunch that app."
)
_CAPTURE_HELP = (
    "macOS denied screen capture. Open System Settings > Privacy & Security > "
    "Screen & System Audio Recording (\"Screen Recording\" on older macOS), enable "
    "the app that runs this Python process, then fully quit and relaunch that app."
)


# --------------------------------------------------------------------------- errors

class NativeError(RuntimeError):
    """Base class for native desktop I/O failures.

    Raised for screen capture, guarded arrow-key taps and guarded left clicks
    (:meth:`DesktopIO.click`), e.g. when Quartz returns a nil event. Bad click
    coordinates raise :class:`InvalidPointError` (a ``ValueError``) instead.
    """


class NativeUnavailableError(NativeError):
    """Not on macOS, or the PyObjC frameworks are missing."""


class NativePermissionError(NativeError, PermissionError):
    """A macOS privacy permission (Accessibility / Screen Recording) is missing."""


class InvalidROIError(ValueError):
    """ROI is malformed, empty, or not fully inside one display."""


class InvalidPointError(ValueError):
    """Click point is not a finite real number pair, or is not on any active display."""


# --------------------------------------------------------------------------- geometry

@dataclass(frozen=True)
class Rect:
    """Rectangle in logical desktop points (global Quartz coordinates)."""

    x: float
    y: float
    width: float
    height: float

    def contains_point(self, px: float, py: float) -> bool:
        """Half-open test: the right and bottom edges belong to the next rectangle."""
        return self.x <= px < self.x + self.width and self.y <= py < self.y + self.height

    def contains(self, other: Rect) -> bool:
        eps = 1e-6
        return (
            other.x >= self.x - eps
            and other.y >= self.y - eps
            and other.x + other.width <= self.x + self.width + eps
            and other.y + other.height <= self.y + self.height + eps
        )


def validate_roi(roi: Any, displays: Iterable[Rect] | None = None) -> ROI:
    """Return ``roi`` as a tuple of 4 ints, or raise :class:`InvalidROIError`.

    The ROI needs integer components (Python or NumPy ints; bools and floats
    are rejected) and a positive width and height. If ``displays`` is given,
    the ROI must also lie fully inside one display. A region that spans two
    monitors may have two different backing scales, so it is not allowed.
    """
    if isinstance(roi, (str, bytes)) or not isinstance(roi, Sequence) and not isinstance(roi, np.ndarray):
        raise InvalidROIError(f"ROI must be a 4-item (x, y, width, height) sequence, got {roi!r}")
    items = list(roi)
    if len(items) != 4:
        raise InvalidROIError(f"ROI must have exactly 4 items (x, y, width, height), got {len(items)}")
    values: list[int] = []
    for name, value in zip(("x", "y", "width", "height"), items):
        if isinstance(value, (bool, np.bool_)):
            raise InvalidROIError(f"ROI {name} must be an integer, got bool {value!r}")
        try:
            values.append(operator.index(value))
        except TypeError:
            raise InvalidROIError(f"ROI {name} must be an integer number of points, got {value!r}") from None
    x, y, w, h = values
    if w <= 0 or h <= 0:
        raise InvalidROIError(f"ROI width and height must be positive, got {w}x{h}")
    if w > _MAX_ROI_SIDE or h > _MAX_ROI_SIDE:
        raise InvalidROIError(f"ROI {w}x{h} is implausibly large (limit {_MAX_ROI_SIDE} points per side)")
    if displays is not None:
        screens = list(displays)
        if not screens:
            raise InvalidROIError("no active displays found to validate the ROI against")
        r = Rect(x, y, w, h)
        if not any(d.contains(r) for d in screens):
            bounds = ", ".join(f"({d.x:g},{d.y:g},{d.width:g},{d.height:g})" for d in screens)
            raise InvalidROIError(f"ROI {tuple(values)} is not fully inside one display; displays: {bounds}")
    return x, y, w, h


def validate_point(x: Any, y: Any, displays: Iterable[Rect] | None = None) -> tuple[float, float]:
    """Return ``(x, y)`` as floats in global logical points, or raise :class:`InvalidPointError`.

    Each coordinate must be a real number (Python or NumPy int or float). Bools,
    strings, ``Decimal``, complex values, NaN and infinities are rejected.
    Negative values are fine, since displays left of or above the main display
    have negative coordinates. If ``displays`` is given, the point must lie on
    one of them. The test is half-open, so ``x == right edge`` is off-display.
    """
    values: list[float] = []
    for name, value in (("x", x), ("y", y)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
            raise InvalidPointError(f"click {name} must be a real number of points, got {value!r}")
        try:
            f = float(value)
        except (TypeError, ValueError, OverflowError):
            raise InvalidPointError(f"click {name} is not representable as a float: {value!r}") from None
        if not math.isfinite(f):
            raise InvalidPointError(f"click {name} must be finite, got {value!r}")
        values.append(f)
    px, py = values
    if displays is not None:
        screens = list(displays)
        if not screens:
            raise InvalidPointError("no active displays found to validate the click point against")
        if not any(d.contains_point(px, py) for d in screens):
            bounds = ", ".join(f"({d.x:g},{d.y:g},{d.width:g},{d.height:g})" for d in screens)
            raise InvalidPointError(f"click point ({px:g},{py:g}) is not on any active display; displays: {bounds}")
    return px, py


def _validate_hold(hold: Any) -> float:
    if isinstance(hold, (bool, np.bool_)) or not isinstance(hold, numbers.Real) or not math.isfinite(float(hold)):
        raise ValueError(f"hold must be a finite number of seconds, got {hold!r}")
    hold = float(hold)
    if not 0.0 <= hold <= _MAX_CLICK_HOLD:
        raise ValueError(f"hold must be between 0 and {_MAX_CLICK_HOLD} seconds, got {hold:g}")
    return hold


@dataclass(frozen=True)
class HeldMouse:
    """A left button whose mouse-up has not been delivered yet.

    ``pid`` is the process that got the mouse-down. ``mode`` is the channel
    that carried it (``"hid"`` or ``"pid"``). ``window_id`` is the hit-test
    window, or None if window info was unavailable.
    """

    x: float
    y: float
    pid: int
    mode: str
    window_id: int | None = None


def _normalize_to_points(img: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resample an ``(ph, pw, 3)`` pixel image to ``(height, width, 3)``.

    Integer Retina factors (2x, 3x) use an exact box average. Other factors
    (scaled display modes, rounding) use Pillow's BOX filter, or
    nearest-neighbour if Pillow is missing.
    """
    ph, pw = img.shape[:2]
    if (pw, ph) == (width, height):
        return np.ascontiguousarray(img, dtype=np.uint8)
    if pw % width == 0 and ph % height == 0 and pw // width == ph // height:
        f = pw // width
        blocks = img.reshape(height, f, width, f, 3).astype(np.uint32)
        out = (blocks.sum(axis=(1, 3)) + (f * f) // 2) // (f * f)
        return out.astype(np.uint8)
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover - Pillow is a declared dependency
        ys = np.minimum((np.arange(height) + 0.5) * ph / height, ph - 1).astype(np.intp)
        xs = np.minimum((np.arange(width) + 0.5) * pw / width, pw - 1).astype(np.intp)
        return np.ascontiguousarray(img[ys][:, xs], dtype=np.uint8)
    box = getattr(getattr(Image, "Resampling", Image), "BOX")
    return np.asarray(Image.fromarray(img, "RGB").resize((width, height), box), dtype=np.uint8)


def _rgb_channel_offsets(bitmap_info: int, bits_per_pixel: int) -> tuple[int, int, int]:
    """Byte offsets of R, G, B within one pixel for an 8-bit-per-channel CGImage."""
    if bitmap_info & 0x100:  # kCGBitmapFloatComponents
        raise NativeError("captured image uses float components (HDR); unsupported")
    alpha = bitmap_info & 0x1F  # kCGBitmapAlphaInfoMask
    order = bitmap_info & 0x7000  # kCGBitmapByteOrderMask
    if bits_per_pixel == 24:
        if alpha != 0:
            raise NativeError(f"unexpected 24-bit pixel layout (alpha info {alpha})")
        return (0, 1, 2)
    if bits_per_pixel != 32:
        raise NativeError(f"unsupported captured pixel size: {bits_per_pixel} bits")
    if alpha in (2, 4, 6):  # PremultipliedFirst, First, NoneSkipFirst -> A R G B
        logical = (1, 2, 3)
    elif alpha in (1, 3, 5, 0):  # PremultipliedLast, Last, NoneSkipLast, None -> R G B A
        logical = (0, 1, 2)
    else:
        raise NativeError(f"unsupported alpha layout in captured image: {alpha}")
    if order == 0x2000:  # kCGBitmapByteOrder32Little: bytes reversed within each word
        return tuple(3 - i for i in logical)  # type: ignore[return-value]
    if order in (0, 0x4000):  # default / 32Big
        return logical
    raise NativeError(f"unsupported byte order in captured image: {order:#x}")


# (C1): the live capture is 32-bit BGRA (little-endian, premultiplied/skip first). v16.5 copied the
# CFData into ``bytes`` and reordered channels with a numpy fancy index: 4.8 ms CPU per 1536x1188 frame (~9 % of a
# core at 18 fps, live ``sample``: ascontiguousarray 192 of 2088 samples) plus 1 extra copy. The fast path reads the
# CFData buffer in place and lets OpenCV swap channels (0.1 ms, bit-identical); every other layout keeps the numpy
# path. The result never aliases the CFData memory (cvtColor and the fallback both allocate).
FAST_CONVERT = True     # kill switch


def _pixel_view(data: Any) -> np.ndarray:
    """uint8 array over a CFData/NSData pixel buffer without the ``bytes`` copy (falls back to it)."""
    try:
        return np.frombuffer(memoryview(data), dtype=np.uint8)
    except (TypeError, ValueError, BufferError):
        return np.frombuffer(_buffer_bytes(data), dtype=np.uint8)


_CV_CODES: dict = {}


def _fast_rgb(rows: np.ndarray, offsets: tuple[int, int, int]) -> Optional[np.ndarray]:
    """Contiguous (h, w, 3) RGB from an (h, w, 4) pixel view via cv2.cvtColor, or None (caller's numpy path)."""
    if rows.ndim != 3 or rows.shape[2] != 4 or tuple(offsets) not in ((2, 1, 0), (0, 1, 2)):
        return None
    try:
        import cv2
    except ImportError:
        return None
    code = cv2.COLOR_BGRA2RGB if tuple(offsets) == (2, 1, 0) else cv2.COLOR_RGBA2RGB
    try:
        out = cv2.cvtColor(rows, code)
    except cv2.error:
        try:
            out = cv2.cvtColor(np.ascontiguousarray(rows), code)
        except cv2.error:
            return None
    if out.shape != rows.shape[:2] + (3,) or out.dtype != np.uint8:
        return None
    return out


def _buffer_bytes(data: Any) -> bytes:
    """Convert a CFData/NSData proxy (or anything buffer-like) to ``bytes``."""
    try:
        return bytes(memoryview(data))
    except TypeError:
        pass
    getter = getattr(data, "bytes", None)
    if callable(getter):
        raw = getter()
        if hasattr(raw, "tobytes"):
            return raw.tobytes()
        length = data.length() if callable(getattr(data, "length", None)) else len(raw)
        return bytes(raw[:length])
    raise NativeError(f"cannot read pixel buffer of type {type(data).__name__}")


# --------------------------------------------------------------------------- interface

class NativeIO(Protocol):
    """The I/O surface the controller depends on."""

    target_bundle: str

    def capture(self, roi: tuple[int, int, int, int]) -> np.ndarray: ...
    def frontmost(self) -> bool: ...
    def tap(self, direction: Direction) -> bool: ...
    def click(self, x: float, y: float) -> bool: ...
    def release_all(self) -> None: ...
    def emergency_pressed(self) -> bool: ...
    def permissions(self) -> dict[str, bool]: ...


# --------------------------------------------------------------------------- real macOS

def _carbon_front_process() -> Any:
    """``() -> pid`` via Carbon GetFrontProcess/GetProcessPID (ApplicationServices, read-only), or None."""
    try:
        import ctypes
        lib = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
        get_front, get_pid = lib.GetFrontProcess, lib.GetProcessPID
    except Exception:
        return None

    class _PSN(ctypes.Structure):
        _fields_ = [("hi", ctypes.c_uint32), ("lo", ctypes.c_uint32)]

    get_front.argtypes = [ctypes.POINTER(_PSN)]
    get_front.restype = ctypes.c_int32
    get_pid.argtypes = [ctypes.POINTER(_PSN), ctypes.POINTER(ctypes.c_int32)]
    get_pid.restype = ctypes.c_int32

    def front() -> int | None:
        psn, pid = _PSN(), ctypes.c_int32(0)
        if get_front(ctypes.byref(psn)) != 0 or get_pid(ctypes.byref(psn), ctypes.byref(pid)) != 0:
            return None
        return pid.value if pid.value > 0 else None
    return front


APP_SHIM_EXECUTABLE = "app_mode_loader"
APP_SHIM_FOLDER = "Chrome Apps"


def is_chrome_app_shim(bundle: Any, executable: Any = None, browser_bundle: str = "com.google.Chrome") -> bool:
    """Is this process an installed Chrome web app (PWA) shim of ``browser_bundle``?

    (IQOS CLUB app): Chrome launches each installed web app as its own macOS app, a shim bundle
    ``~/Applications/Chrome Apps.localized/<Name>.app`` whose executable is ``app_mode_loader`` and whose
    bundle id is ``<browser bundle>.app.<app id>`` (``com.google.Chrome.app.gfidloofeaphmbopmmcoabhhbkakcdje``).
    The shim is the frontmost app while its window is in front and (current Chrome, "remote Cocoa") it owns
    that window in the window list. Read-only, string checks only."""
    b = str(bundle or "")
    if browser_bundle and b.startswith(browser_bundle + ".app."):
        return True
    path = str(executable or "")
    if path.rsplit("/", 1)[-1] == APP_SHIM_EXECUTABLE and APP_SHIM_FOLDER in path:
        # Only shims of a Chrome-family browser (bundle prefix com.google.Chrome*) or of unknown bundle.
        return not b or b.startswith(browser_bundle or "com.google.Chrome")
    return False


def _app_executable(app: Any) -> str | None:
    """Executable path of an NSRunningApplication (or fake), None when unavailable."""
    try:
        url = getattr(app, "executableURL", None)
        url = url() if callable(url) else None
        path = url.path() if url is not None and hasattr(url, "path") else url
        return None if path is None else str(path)
    except Exception:
        return None


class DesktopIO:
    """Real macOS implementation built on PyObjC Quartz and AppKit.

    Parameters
    ----------
    target_bundle:
        Bundle identifier of the only app allowed to receive key events.
    accept_app_shims:
        also accept an installed web app (PWA) shim of ``target_bundle`` (e.g. the "IQOS CLUB" app,
        ``com.google.Chrome.app.<id>``) as the target: frontmost check, top-window guard, window lookup,
        key/click destination (the shim PID, which owns the PWA window) and :meth:`focus_target`.
        Default True; ignored while ``target_pid`` pins one process.
    quartz, appkit, screencapturekit:
        Optional injected modules (for tests). When left out, they are
        imported the first time they are needed.
    post_mode:
        ``"pid"`` (default) sends events with ``CGEventPostToPid`` straight to
        the target process. Even if focus changes during a tap, the event
        cannot reach another app. ``"hid"`` sends to the global HID tap, which
        is closest to real hardware but relies only on the frontmost check.
    strict_frontmost:
        Also checks that the top normal-layer on-screen window belongs to the
        target. This guards against a stale ``NSWorkspace`` answer.
    latch_emergency:
        Once Escape has been seen, :meth:`emergency_pressed` keeps returning
        True, and :meth:`tap` and :meth:`click` keep refusing until
        :meth:`clear_emergency`.
    click_mode:
        Channel for :meth:`click`. ``"hid"`` (default) or ``"pid"``. This is
        separate from ``post_mode``, because ``CGEventPostToPid`` mouse events
        do not reliably reach web content (see the module docstring).
    """

    def __init__(
        self,
        target_bundle: str = "com.google.Chrome",
        *,
        target_pid: int | None = None,
        quartz: Any = None,
        appkit: Any = None,
        screencapturekit: Any = None,
        post_mode: str = "pid",
        strict_frontmost: bool = True,
        latch_emergency: bool = True,
        platform: str | None = None,
        click_mode: str = "hid",
        front_process: Any = None,
        accept_app_shims: bool = True,
    ) -> None:
        if not target_bundle or not isinstance(target_bundle, str):
            raise ValueError("target_bundle must be a non-empty bundle identifier")
        if post_mode not in ("pid", "hid"):
            raise ValueError("post_mode must be 'pid' or 'hid'")
        if click_mode not in ("pid", "hid"):
            raise ValueError("click_mode must be 'pid' or 'hid'")
        if target_pid is not None and (type(target_pid) is not int or target_pid<=0):
            raise ValueError("target_pid must be a positive process ID")
        self.target_bundle = target_bundle
        self.target_pid = target_pid
        self.post_mode = post_mode
        self.strict_frontmost = strict_frontmost
        self.latch_emergency = latch_emergency
        self._platform = platform if platform is not None else sys.platform
        self._quartz = quartz
        self._appkit = appkit
        self._quartz_injected = quartz is not None
        self._screencapturekit = screencapturekit
        self._lock = threading.RLock()
        self.click_mode = click_mode
        self._held: dict[int, int | None] = {}  # keycode -> pid it was sent to (None = HID)
        self._held_mouse: HeldMouse | None = None  # left button awaiting its mouse-up
        self.last_click_result: str | None = None  # "clicked", "blocked:<why>", "aborted:<why>"
        self._source: Any = None
        self._emergency_latched = False
        self.last_capture_scale: tuple[float, float] | None = None
        # runtime: direct (uncached) frontmost-process reader, see _direct_front_pid. ``front_process`` may be
        # injected (a callable returning a PID or None); with injected Quartz and no reader it stays off (fakes).
        self._front_process = front_process
        self._front_process_ready = front_process is not None
        self._bundle_by_pid: dict[int, str | None] = {}
        self._accept_by_pid: dict[int, bool] = {}
        self.accept_app_shims = bool(accept_app_shims)
        self.last_front: dict[str, Any] = {}     # diagnostics of the last frontmost decision (recorder)

    # -- lazy dependencies ------------------------------------------------------

    def _require_platform(self) -> None:
        if self._platform != "darwin" and (self._quartz is None or self._appkit is None):
            raise NativeUnavailableError(f"DesktopIO needs macOS; running on {self._platform!r}. Use DryRunIO.")

    @property
    def quartz(self) -> Any:
        if self._quartz is None:
            self._require_platform()
            try:
                import Quartz  # type: ignore[import-not-found]
            except ImportError as exc:
                raise NativeUnavailableError("PyObjC Quartz is not installed (pip install pyobjc-framework-Quartz)") from exc
            self._quartz = Quartz
        return self._quartz

    @property
    def appkit(self) -> Any:
        if self._appkit is None:
            self._require_platform()
            try:
                import AppKit  # type: ignore[import-not-found]
            except ImportError as exc:
                raise NativeUnavailableError("PyObjC AppKit is not installed (pip install pyobjc-framework-Cocoa)") from exc
            self._appkit = AppKit
        return self._appkit

    def _const(self, name: str) -> int:
        return getattr(self.quartz, name, _QUARTZ_DEFAULTS[name])

    # -- permissions --------------------------------------------------------------

    def _preflight(self, name: str) -> bool | None:
        fn = getattr(self.quartz, name, None)
        if fn is None:
            return None
        try:
            return bool(fn())
        except Exception:
            return None

    def _accessibility_trusted(self) -> bool:
        value = self._preflight("CGPreflightPostEventAccess")
        if value is not None:
            return value
        if self._quartz_injected:
            return False
        try:  # Older PyObjC: AXIsProcessTrusted lives in ApplicationServices.
            from ApplicationServices import AXIsProcessTrusted  # type: ignore[import-not-found]
        except ImportError:
            return False
        try:
            return bool(AXIsProcessTrusted())
        except Exception:
            return False

    def permissions(self) -> dict[str, bool]:
        """Report the current privacy grants without prompting the user.

        Keys: ``capture`` (Screen Recording) and ``accessibility`` (posting
        events), plus ``input_monitoring`` (listen access, which some macOS
        versions require before :meth:`emergency_pressed` can see Escape).
        A value that cannot be determined is reported as ``False``.
        """
        try:
            capture = bool(self._preflight("CGPreflightScreenCaptureAccess"))
            accessibility = self._accessibility_trusted()
            listen = self._preflight("CGPreflightListenEventAccess")
        except NativeUnavailableError:
            return {"capture": False, "accessibility": False, "input_monitoring": False}
        return {"capture": capture, "accessibility": accessibility, "input_monitoring": bool(listen)}

    def request_permissions(self) -> dict[str, bool]:
        """Ask macOS to show its permission prompts, then report the result.

        This is never called automatically. The root/UI decides when to call
        it. Grants usually only take effect after the host app is relaunched.
        """
        q = self.quartz
        for name in ("CGRequestScreenCaptureAccess", "CGRequestPostEventAccess"):
            fn = getattr(q, name, None)
            if fn is not None:
                try:
                    fn()
                except Exception:
                    pass
        return self.permissions()

    # -- displays & capture --------------------------------------------------------

    def displays(self) -> list[Rect]:
        """Bounds of the active displays, in logical points."""
        return [rect for _, rect in self._display_list()]

    def _display_list(self) -> list[tuple[int, Rect]]:
        q = self.quartz
        result = q.CGGetActiveDisplayList(32, None, None)
        if not isinstance(result, tuple) or len(result) != 3:
            raise NativeError(f"unexpected CGGetActiveDisplayList result: {result!r}")
        err, ids, count = result
        if err != 0:
            raise NativeError(f"CGGetActiveDisplayList failed with CGError {err}")
        out = []
        for did in list(ids or ())[: int(count)]:
            b = q.CGDisplayBounds(did)
            out.append((did, Rect(float(b.origin.x), float(b.origin.y), float(b.size.width), float(b.size.height))))
        return out

    def capture(self, roi: tuple[int, int, int, int], *, native: bool = False) -> np.ndarray:
        """Capture ``roi`` (logical points) and return a contiguous RGB uint8 array.

        The shape is ``(height, width, 3)`` by default. With ``native=True``
        it is the backing-pixel size, e.g. ``(2h, 2w, 3)`` on Retina.
        Raises :class:`InvalidROIError`, :class:`NativePermissionError`
        or :class:`NativeError`.
        """
        displays = self._display_list()
        x, y, w, h = validate_roi(roi, [r for _, r in displays])
        if self._preflight("CGPreflightScreenCaptureAccess") is False:
            # If we skipped this check, the legacy API would "succeed" but return only
            # wallpaper and our own windows, so denial must be caught here.
            raise NativePermissionError(_CAPTURE_HELP)
        image = self._capture_cgimage(x, y, w, h, displays)
        pixels = self._cgimage_to_rgb(image)
        ph, pw = pixels.shape[:2]
        self.last_capture_scale = (pw / w, ph / h)
        if native:
            return pixels
        return _normalize_to_points(pixels, w, h)

    def _capture_cgimage(self, x: int, y: int, w: int, h: int, displays: list[tuple[int, Rect]]) -> Any:
        q = self.quartz
        errors: list[str] = []
        rect = q.CGRectMake(x, y, w, h)

        create = getattr(q, "CGWindowListCreateImage", None)
        if create is not None:
            try:
                image = create(
                    rect,
                    self._const("kCGWindowListOptionOnScreenOnly"),
                    self._const("kCGNullWindowID"),
                    self._const("kCGWindowImageBestResolution"),
                )
                if image is not None:
                    return image
                errors.append("CGWindowListCreateImage returned nil")
            except Exception as exc:  # removed/obsoleted symbol on newer macOS
                errors.append(f"CGWindowListCreateImage failed: {exc}")

        by_display = getattr(q, "CGDisplayCreateImageForRect", None)
        if by_display is not None:
            roi_rect = Rect(x, y, w, h)
            for did, bounds in displays:
                if bounds.contains(roi_rect):
                    try:
                        local = q.CGRectMake(x - bounds.x, y - bounds.y, w, h)
                        image = by_display(did, local)
                        if image is not None:
                            return image
                        errors.append("CGDisplayCreateImageForRect returned nil")
                    except Exception as exc:
                        errors.append(f"CGDisplayCreateImageForRect failed: {exc}")
                    break

        image = self._capture_screencapturekit(x, y, w, h, errors)
        if image is not None:
            return image

        if self._preflight("CGPreflightScreenCaptureAccess") is not True:
            raise NativePermissionError(_CAPTURE_HELP + " (" + "; ".join(errors or ["no capture API available"]) + ")")
        raise NativeError("screen capture failed: " + "; ".join(errors or ["no capture API available"]))

    def _capture_screencapturekit(self, x: int, y: int, w: int, h: int, errors: list[str]) -> Any:
        """Last-resort fallback: ScreenCaptureKit (macOS 15.2+), if its PyObjC package is installed.

        It is only auto-imported when Quartz itself was not injected. That way,
        tests running against fakes can never reach a real capture API.
        """
        sck = self._screencapturekit
        if sck is None:
            if self._quartz_injected or self._platform != "darwin":
                return None
            try:
                import ScreenCaptureKit as sck  # type: ignore[import-not-found,no-redef]
            except ImportError:
                return None
        manager = getattr(sck, "SCScreenshotManager", None)
        if manager is None or not hasattr(manager, "captureImageInRect_completionHandler_"):
            return None
        done = threading.Event()
        box: dict[str, Any] = {}

        def handler(image: Any, error: Any) -> None:
            box["image"], box["error"] = image, error
            done.set()

        try:
            manager.captureImageInRect_completionHandler_(self.quartz.CGRectMake(x, y, w, h), handler)
        except Exception as exc:
            errors.append(f"ScreenCaptureKit failed: {exc}")
            return None
        if not done.wait(2.0):
            errors.append("ScreenCaptureKit timed out")
            return None
        if box.get("image") is None:
            errors.append(f"ScreenCaptureKit returned no image ({box.get('error')})")
        return box.get("image")

    def _cgimage_to_rgb(self, image: Any) -> np.ndarray:
        q = self.quartz
        pw, ph = int(q.CGImageGetWidth(image)), int(q.CGImageGetHeight(image))
        if pw <= 0 or ph <= 0:
            raise NativeError(f"captured image is empty ({pw}x{ph})")
        bpc = int(q.CGImageGetBitsPerComponent(image))
        bpp = int(q.CGImageGetBitsPerPixel(image))
        if bpc != 8:
            raise NativeError(f"unsupported captured image depth: {bpc} bits per component")
        offsets = _rgb_channel_offsets(int(q.CGImageGetBitmapInfo(image)), bpp)
        stride = int(q.CGImageGetBytesPerRow(image))
        data = q.CGDataProviderCopyData(q.CGImageGetDataProvider(image))
        if data is None:
            raise NativeError("could not read captured pixel data")
        raw = _pixel_view(data) if FAST_CONVERT else np.frombuffer(_buffer_bytes(data), dtype=np.uint8)
        step = bpp // 8
        if stride < pw * step or raw.size < stride * (ph - 1) + pw * step:
            raise NativeError("captured pixel buffer is smaller than its declared geometry")
        if raw.size < stride * ph:  # Last row may lack padding.
            raw = np.concatenate([raw, np.zeros(stride * ph - raw.size, np.uint8)])
        rows = raw[: stride * ph].reshape(ph, stride)[:, : pw * step].reshape(ph, pw, step)
        if FAST_CONVERT:
            out = _fast_rgb(rows, offsets)
            if out is not None:
                return out
        return np.ascontiguousarray(rows[:, :, list(offsets)])

    # -- focus guard -----------------------------------------------------------------

    def _accepts_app(self, bundle: Any, executable: Any = None) -> bool:
        """is an app with this bundle id / executable the target (Chrome itself or one of its PWA shims)?"""
        if bundle is not None and bundle == self.target_bundle:
            return True
        return (self.accept_app_shims and self.target_pid is None
                and is_chrome_app_shim(bundle, executable, self.target_bundle))

    def _app_accepted(self, app: Any) -> bool:
        if app is None:
            return False
        try:
            bundle = app.bundleIdentifier()
        except Exception:
            bundle = None
        if bundle == self.target_bundle:
            return True
        return self._accepts_app(bundle, _app_executable(app))

    def is_target_pid(self, pid: Any) -> bool:
        """does process ``pid`` belong to the target (Chrome or one of its web app shims)? Read-only,
        cached per PID. With ``target_pid`` only that process counts."""
        try:
            pid = int(pid)
        except Exception:
            return False
        if pid <= 0:
            return False
        if self.target_pid is not None:
            return pid == self.target_pid and self._bundle_of(pid) == self.target_bundle
        if pid in self._accept_by_pid:
            return self._accept_by_pid[pid]
        ok = False
        try:
            app = self.appkit.NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
            ok = self._app_accepted(app)
        except Exception:
            ok = self._bundle_of(pid) == self.target_bundle
        if len(self._accept_by_pid) > 64:
            self._accept_by_pid.clear()
        self._accept_by_pid[pid] = ok
        return ok

    def _target_pids(self) -> set[int]:
        ws = self.appkit.NSWorkspace.sharedWorkspace()
        pids = set()
        for app in ws.runningApplications() or ():
            if self._app_accepted(app) and (self.target_pid is None or int(app.processIdentifier())==self.target_pid):
                pids.add(int(app.processIdentifier()))
        return pids

    def focus_target(self) -> bool:
        """Bring the configured app forward after the user starts a bot run.

        This never changes tabs or clicks a game control. The caller still
        verifies foreground ownership and recognizes a board before any key.

        Chrome or one of its web app shims (IQOS CLUB app) already in front -> nothing is activated
        (activating Chrome would cover the PWA window with a browser window). Otherwise the target app whose
        window is highest in the on-screen window list is activated (the PWA when it was used last), and
        Chrome itself when no target window is listed.
        """
        try:
            if self.frontmost_target_pid() is not None:
                return True
        except NativeUnavailableError:
            raise
        except Exception:
            pass
        apps = [app for app in (self.appkit.NSWorkspace.sharedWorkspace().runningApplications() or ())
                if self._app_accepted(app) and (self.target_pid is None or int(app.processIdentifier())==self.target_pid)]
        if not apps:
            return False
        by_pid = {int(app.processIdentifier()): app for app in apps}
        chosen = None
        try:
            for info in self._window_infos() or ():
                if int(info.get("kCGWindowLayer", 0)) != 0:
                    continue
                owner = int(info.get("kCGWindowOwnerPID", -1))
                if owner in by_pid:
                    chosen = by_pid[owner]
                    break
        except NativeUnavailableError:
            raise
        except Exception:
            chosen = None
        if chosen is None:
            chosen = next((app for app in apps if app.bundleIdentifier() == self.target_bundle), apps[0])
        option=getattr(self.appkit,'NSApplicationActivateIgnoringOtherApps',2)
        return bool(chosen.activateWithOptions_(option))

    def _window_infos(self) -> Any:
        """On-screen window list, front to back (owner/layer/bounds readable without Screen Recording), or
        None when the API is missing."""
        q = self.quartz
        copy = getattr(q, "CGWindowListCopyWindowInfo", None)
        if copy is None:
            return None
        options = self._const("kCGWindowListOptionOnScreenOnly") | self._const("kCGWindowListExcludeDesktopElements")
        return copy(options, self._const("kCGNullWindowID"))

    def _direct_front_pid(self) -> int | None:
        """PID of the frontmost process read straight from LaunchServices on the CALLING thread, or None.

        runtime (live "5.84 s freezes"): ``NSWorkspace.frontmostApplication`` is a cache that AppKit
        refreshes from workspace notifications on the MAIN thread. In the bot (worker thread, Qt main thread,
        bot windows hidden behind Chrome) it kept the previous app for ~5 s after a short focus loss (crash
        alert of an unrelated Python process / a click into another app), so the worker stayed "Paused ·
        return to Chrome" ~5 s after Chrome was back (system log: Chrome front again after 1.8-3.0 s, bot
        resumed 5.05 s after the pause every time). Carbon ``GetFrontProcess`` + ``GetProcessPID`` asks
        LaunchServices synchronously (read-only, ~0.01 ms after the first call). Unavailable -> None (callers
        fall back to NSWorkspace)."""
        if not self._front_process_ready:
            self._front_process_ready = True
            if not self._quartz_injected and self._platform == "darwin":
                self._front_process = _carbon_front_process()
        fn = self._front_process
        if fn is None:
            return None
        try:
            pid = fn()
        except Exception:
            return None
        return int(pid) if pid else None

    def _bundle_of(self, pid: int) -> str | None:
        if pid in self._bundle_by_pid:
            return self._bundle_by_pid[pid]
        bundle = None
        try:
            app = self.appkit.NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
            bundle = None if app is None else app.bundleIdentifier()
        except Exception:
            bundle = None
        if len(self._bundle_by_pid) > 64:
            self._bundle_by_pid.clear()
        self._bundle_by_pid[pid] = bundle
        return bundle

    def frontmost_target_pid(self) -> int | None:
        """PID of the target app if it is the frontmost app (no window check), else None.

        The direct LaunchServices answer wins when available (current on any thread); NSWorkspace is the
        fallback. ``last_front`` keeps both answers for diagnostics."""
        app = self.appkit.NSWorkspace.sharedWorkspace().frontmostApplication()
        ns_pid = None if app is None else int(app.processIdentifier())
        ns_ok = self._app_accepted(app)       # Chrome or a Chrome web app shim (IQOS CLUB app)
        direct = self._direct_front_pid()
        if direct is not None:
            pid = direct if (direct == ns_pid and ns_ok) or self.is_target_pid(direct) else None
        else:
            pid = ns_pid if ns_ok else None
        self.last_front = {"ns": ns_pid, "direct": direct, "pid": pid}
        if pid is not None and self.target_pid is not None and pid != self.target_pid:
            return None
        return pid

    def _frontmost_pid(self) -> int | None:
        """PID that input goes to: the frontmost app if it is the target, else None.

        with ``strict_frontmost`` the top window must belong to the frontmost app, or (Chrome <-> its web
        app shim, e.g. Chrome reported frontmost while the IQOS CLUB window is on top) to another target
        process; then that window's OWNER is returned, so keys and clicks go to the process that owns the
        visible top window (the screen capture shows that window too). Never another app."""
        pid = self.frontmost_target_pid()
        if pid is None:
            return None
        if self.strict_frontmost:
            owner = self._top_window_owner()
            if owner is None or (owner != pid and not (self.target_pid is None and self.is_target_pid(owner))):
                self.last_front["top_window"] = False
                return None
            if owner != pid:
                self.last_front["owner"] = owner
            return owner
        return pid

    def _top_window_owner(self) -> int | None:
        """Owner PID of the top on-screen layer-0 window (see :meth:`_top_window_owned_by`); None if there
        is none. Without the window API the frontmost answer is trusted (returns the front PID)."""
        q = self.quartz
        if getattr(q, "CGWindowListCopyWindowInfo", None) is None:
            return self.last_front.get("pid")
        infos = self._window_infos()
        if not infos:
            return None
        for info in infos:  # Front-to-back order.
            if int(info.get("kCGWindowLayer", 0)) != 0:
                continue
            bounds = info.get("kCGWindowBounds") or {}
            if float(bounds.get("Width", 1)) < 2 or float(bounds.get("Height", 1)) < 2:
                continue
            owner = int(info.get("kCGWindowOwnerPID", -1))
            return owner if owner > 0 else None
        return None

    def _top_window_owned_by(self, pid: int) -> bool:
        """Is the top on-screen window at layer 0 owned by ``pid``?

        Owner PID and layer can be read without Screen Recording permission.
        If the API is missing, we trust NSWorkspace alone.
        """
        q = self.quartz
        copy = getattr(q, "CGWindowListCopyWindowInfo", None)
        if copy is None:
            return True
        options = self._const("kCGWindowListOptionOnScreenOnly") | self._const("kCGWindowListExcludeDesktopElements")
        infos = copy(options, self._const("kCGNullWindowID"))
        if not infos:
            return False
        for info in infos:  # Front-to-back order.
            if int(info.get("kCGWindowLayer", 0)) != 0:
                continue  # Skip menu bar, Dock, floating overlays (including our own HUD).
            bounds = info.get("kCGWindowBounds") or {}
            if float(bounds.get("Width", 1)) < 2 or float(bounds.get("Height", 1)) < 2:
                continue
            return int(info.get("kCGWindowOwnerPID", -1)) == pid
        return False

    def frontmost(self) -> bool:
        """True when the target bundle owns focus (and the top window, if strict)."""
        try:
            return self._frontmost_pid() is not None
        except NativeUnavailableError:
            raise
        except Exception:
            return False

    # -- input -------------------------------------------------------------------------

    def _event_source(self) -> Any:
        if self._source is None:
            q = self.quartz
            # A private source keeps synthetic events out of the HID key state, so
            # emergency_pressed() only reacts to the physical keyboard.
            self._source = q.CGEventSourceCreate(self._const("kCGEventSourceStatePrivate"))
        return self._source

    def _post_key(self, keycode: int, down: bool, pid: int | None) -> None:
        q = self.quartz
        event = q.CGEventCreateKeyboardEvent(self._event_source(), keycode, down)
        if event is None:
            raise NativeError(f"CGEventCreateKeyboardEvent returned nil for key {keycode}")
        if keycode in ARROW_KEYCODES.values() and hasattr(q, "CGEventSetFlags"):
            q.CGEventSetFlags(event, _ARROW_FLAGS)
        if pid is not None:
            q.CGEventPostToPid(pid, event)
        else:
            q.CGEventPost(self._const("kCGHIDEventTap"), event)

    def tap(self, direction: Direction) -> bool:
        """Press and release one arrow key in the target app.

        Returns False (and sends nothing) when the target is not frontmost or
        the emergency stop is active. Raises :class:`NativePermissionError`
        when Accessibility access is missing.
        """
        direction = Direction(direction)
        keycode = ARROW_KEYCODES[direction]
        with self._lock:
            if self.emergency_pressed():
                return False
            if not self._accessibility_trusted():
                raise NativePermissionError(_ACCESSIBILITY_HELP)
            try:
                pid = self._frontmost_pid()
            except NativeUnavailableError:
                raise
            except Exception:
                return False
            if pid is None:
                return False
            dest = pid if self.post_mode == "pid" else None
            self._post_key(keycode, True, dest)
            self._held[keycode] = dest
            # If the key-up raises, the key stays in _held so release_all() retries it.
            self._post_key(keycode, False, dest)
            self._held.pop(keycode, None)
            return True

    # -- mouse -------------------------------------------------------------------------

    def _click_window(self, pid: int, px: float, py: float) -> tuple[bool, int | None]:
        """Would a click at the point land in a window owned by ``pid``?

        Returns ``(ok, window_id)``. Walks on-screen windows front to back and
        stops at the first one at a click-blocking layer whose bounds contain
        the point. If the API is missing we trust the frontmost check alone and
        return ``(True, None)``. An empty window list means ``(False, None)``.
        """
        q = self.quartz
        copy = getattr(q, "CGWindowListCopyWindowInfo", None)
        if copy is None:
            return True, None
        options = self._const("kCGWindowListOptionOnScreenOnly") | self._const("kCGWindowListExcludeDesktopElements")
        infos = copy(options, self._const("kCGNullWindowID"))
        if not infos:
            return False, None
        for info in infos:  # Front-to-back order.
            if int(info.get("kCGWindowLayer", 0)) not in _CLICK_BLOCKING_LAYERS:
                continue
            b = info.get("kCGWindowBounds") or {}
            wx, wy = float(b.get("X", 0)), float(b.get("Y", 0))
            ww, wh = float(b.get("Width", 0)), float(b.get("Height", 0))
            if ww < 2 or wh < 2 or not Rect(wx, wy, ww, wh).contains_point(px, py):
                continue
            if int(info.get("kCGWindowOwnerPID", -1)) != pid:
                return False, None
            wid = info.get("kCGWindowNumber")
            return True, (int(wid) if wid is not None else None)
        return False, None  # Point is not over any target window (desktop, gap, other display).

    def _click_guard(self, px: float, py: float, *, expect_pid: int | None = None,
                     check_displays: bool = False) -> tuple[int, int | None] | str:
        """Return ``(pid, window_id)`` if a click may go to (px, py) now, else a reason string."""
        if check_displays:
            try:
                validate_point(px, py, self.displays())
            except NativeUnavailableError:
                raise
            except Exception:
                return "point-off-display"
        try:
            pid = self._frontmost_pid()
        except NativeUnavailableError:
            raise
        except Exception:
            return "focus-error"
        if pid is None:
            return "not-frontmost"
        if expect_pid is not None and pid != expect_pid:
            return "focus-changed"
        try:
            ok, wid = self._click_window(pid, px, py)
        except NativeUnavailableError:
            raise
        except Exception:
            return "window-info-error"
        if not ok:
            return "point-not-in-target-window"
        return pid, wid

    def _mouse_event(self, down: bool, px: float, py: float, window_id: int | None) -> Any:
        q = self.quartz
        kind = self._const("kCGEventLeftMouseDown" if down else "kCGEventLeftMouseUp")
        point = q.CGPointMake(px, py) if hasattr(q, "CGPointMake") else (px, py)
        event = q.CGEventCreateMouseEvent(self._event_source(), kind, point, self._const("kCGMouseButtonLeft"))
        if event is None:
            raise NativeError(f"CGEventCreateMouseEvent returned nil for left mouse {'down' if down else 'up'}")
        setter = getattr(q, "CGEventSetIntegerValueField", None)
        if setter is not None:
            setter(event, self._const("kCGMouseEventClickState"), 1)  # Single click, never a double-click.
            if window_id is not None:
                # Needed for PostToPid routing. The WindowServer recomputes them for HID.
                setter(event, self._const("kCGMouseEventWindowUnderMousePointer"), window_id)
                setter(event, self._const("kCGMouseEventWindowUnderMousePointerThatCanHandleThisEvent"), window_id)
        return event

    def _post_event(self, event: Any, pid: int | None) -> None:
        q = self.quartz
        if pid is not None:
            q.CGEventPostToPid(pid, event)
        else:
            q.CGEventPost(self._const("kCGHIDEventTap"), event)

    def _done(self, ok: bool, result: str) -> bool:
        self.last_click_result = result
        return ok

    def click(self, x: float, y: float, *, hold: float = 0.0) -> bool:
        """Left-click once at global logical point ``(x, y)`` in the target app.

        Returns True when both halves went out with every guard passing. It
        returns False, with :attr:`last_click_result` saying why, in two cases:
        a guard failed before the mouse-down (nothing is sent), or focus or the
        hit-test window changed between the down and the up. In that second
        case the up goes only to the original PID and never to another app.

        Raises :class:`InvalidPointError` for malformed coordinates or a point
        off every active display (no events), :class:`NativePermissionError`
        without Accessibility, and :class:`NativeError` if Quartz cannot create
        the events (checked before anything is sent). If posting the mouse-up
        raises, the button stays in :attr:`held_mouse` and :meth:`release_all`
        retries it. ``hold`` (0 to 0.5 s) is a pause between down and up.
        """
        px, py = validate_point(x, y)
        hold = _validate_hold(hold)
        with self._lock:
            if self._held_mouse is not None:
                self._release_mouse()  # Never start a click on top of a stuck button.
            if self.emergency_pressed():
                return self._done(False, "blocked:emergency")
            if not self._accessibility_trusted():
                raise NativePermissionError(_ACCESSIBILITY_HELP)
            validate_point(px, py, self.displays())
            guard = self._click_guard(px, py)
            if isinstance(guard, str):
                return self._done(False, "blocked:" + guard)
            pid, wid = guard
            down = self._mouse_event(True, px, py, wid)
            up = self._mouse_event(False, px, py, wid)  # Built up front: a nil up never strands a down.
            dest = pid if self.click_mode == "pid" else None
            self._post_event(down, dest)
            self._held_mouse = HeldMouse(px, py, pid, self.click_mode, wid)
            if hold:
                time.sleep(hold)
            # Escape between down and up does not cancel the up: the release
            # finishes cleanup and is not new input. Focus loss does change where it goes.
            recheck = self._click_guard(px, py, expect_pid=pid, check_displays=True)
            if isinstance(recheck, str):
                self._post_event(up, pid)  # PostToPid: cannot reach whatever is in front now.
                self._held_mouse = None
                return self._done(False, "aborted:" + recheck)
            self._post_event(up, dest)
            self._held_mouse = None
            return self._done(True, "clicked")

    def _release_mouse(self) -> None:
        """Deliver the pending mouse-up, if any. Never raises.

        The up goes to the original PID. It goes through the HID tap only when
        the down went that way and that process still owns focus and the
        point, so a stray mouse-up can never land in another app.
        """
        held, self._held_mouse = self._held_mouse, None
        if held is None:
            return
        try:
            dest: int | None = held.pid
            if held.mode == "hid":
                try:
                    guard = self._click_guard(held.x, held.y, expect_pid=held.pid, check_displays=True)
                except Exception:
                    guard = "error"
                if not isinstance(guard, str):
                    dest = None
            self._post_event(self._mouse_event(False, held.x, held.y, held.window_id), dest)
        except Exception:
            pass

    @property
    def held_mouse(self) -> HeldMouse | None:
        return self._held_mouse

    def release_all(self) -> None:
        """Release a pending mouse button and every key this object still believes is held. Never raises.

        In ``pid`` mode the key-up goes only to the process that got the
        key-down. In ``hid`` mode it is sent only while the target is still
        frontmost, so nothing leaks to another app. Browsers clear their
        pressed-key state when they lose focus anyway. A pending mouse-up
        follows :meth:`_release_mouse`.
        """
        with self._lock:
            self._release_mouse()
            held, self._held = dict(self._held), {}
            if not held:
                return
            front: int | None = None
            if any(dest is None for dest in held.values()):
                try:
                    front = self._frontmost_pid()
                except Exception:
                    front = None
            for keycode, dest in held.items():
                if dest is None and front is None:
                    continue
                try:
                    self._post_key(keycode, False, dest)
                except Exception:
                    pass

    @property
    def held_keys(self) -> frozenset[int]:
        return frozenset(self._held)

    # -- emergency stop ----------------------------------------------------------------

    def emergency_pressed(self) -> bool:
        """True while the physical Escape key is down (latched by default).

        Reads the HID system key state, so it works whichever app has focus.
        Polling can miss a press that is shorter than the polling interval.
        """
        if self._emergency_latched:
            return True
        q = self.quartz
        try:
            pressed = bool(q.CGEventSourceKeyState(self._const("kCGEventSourceStateHIDSystemState"), ESCAPE_KEYCODE))
        except Exception:
            pressed = False
        if pressed and self.latch_emergency:
            self._emergency_latched = True
        return pressed

    def clear_emergency(self) -> None:
        self._emergency_latched = False

    # -- lifecycle ---------------------------------------------------------------------

    def close(self) -> None:
        self.release_all()

    def __enter__(self) -> DesktopIO:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# --------------------------------------------------------------------------- dry run

@dataclass
class DryRunIO:
    """In-memory stand-in for :class:`DesktopIO`. It never imports or calls OS APIs.

    ``frames`` may be a single array, an iterable of arrays (one per capture;
    the last one is repeated), or a callable ``roi -> array``. Without it,
    captures return black images of the ROI size. Key inputs are recorded in
    ``events`` as ``("down"|"up", Direction)`` and in ``taps``. Clicks are
    kept apart from those: ``mouse_events`` gets ``("down"|"up", x, y)`` and
    ``clicks`` gets ``(x, y)``. If ``target_window`` is set, a click outside
    it is refused, which stands in for DesktopIO's window hit-test. The same
    guard rules as :class:`DesktopIO` apply.
    """

    target_bundle: str = "com.google.Chrome"
    is_frontmost: bool = True
    escape_down: bool = False
    latch_emergency: bool = True
    perms: dict[str, bool] = field(default_factory=lambda: {"capture": True, "accessibility": True, "input_monitoring": True})
    screens: list[Rect] = field(default_factory=lambda: [Rect(0, 0, 1920, 1080)])
    frames: Any = None
    events: list[tuple[str, Direction]] = field(default_factory=list)
    taps: list[Direction] = field(default_factory=list)
    captures: list[ROI] = field(default_factory=list)
    released: int = 0
    clicks: list[tuple[float, float]] = field(default_factory=list)
    mouse_events: list[tuple[str, float, float]] = field(default_factory=list)
    target_window: Rect | None = None
    last_click_result: str | None = None
    _held: set[Direction] = field(default_factory=set, repr=False)
    _held_mouse: tuple[float, float] | None = field(default=None, repr=False)
    _latched: bool = field(default=False, repr=False)
    _frame_iter: Any = field(default=None, repr=False)
    _last_frame: Any = field(default=None, repr=False)

    def capture(self, roi: tuple[int, int, int, int], *, native: bool = False) -> np.ndarray:
        x, y, w, h = validate_roi(roi, self.screens)
        if not self.perms.get("capture", False):
            raise NativePermissionError(_CAPTURE_HELP)
        self.captures.append((x, y, w, h))
        frame = self._next_frame((x, y, w, h))
        if frame is None:
            return np.zeros((h, w, 3), np.uint8)
        arr = np.asarray(frame)
        if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 3:
            raise NativeError(f"DryRunIO frame must be HxWx3 uint8, got {arr.dtype} {arr.shape}")
        if not native and arr.shape[:2] != (h, w):
            arr = _normalize_to_points(arr, w, h)
        return np.ascontiguousarray(arr)

    def _next_frame(self, roi: ROI) -> Any:
        f = self.frames
        if f is None:
            return None
        if callable(f):
            return f(roi)
        if isinstance(f, np.ndarray):
            return f
        if self._frame_iter is None:
            self._frame_iter = iter(f)
        try:
            self._last_frame = next(self._frame_iter)
        except StopIteration:
            pass
        return self._last_frame

    def frontmost(self) -> bool:
        return self.is_frontmost

    def tap(self, direction: Direction) -> bool:
        direction = Direction(direction)
        if self.emergency_pressed():
            return False
        if not self.perms.get("accessibility", False):
            raise NativePermissionError(_ACCESSIBILITY_HELP)
        if not self.is_frontmost:
            return False
        self.events.append(("down", direction))
        self._held.add(direction)
        self.events.append(("up", direction))
        self._held.discard(direction)
        self.taps.append(direction)
        return True

    def press(self, direction: Direction) -> None:
        """Test helper: simulate a key-down with no key-up (e.g. after a crash mid-tap)."""
        direction = Direction(direction)
        self.events.append(("down", direction))
        self._held.add(direction)

    def click(self, x: float, y: float, *, hold: float = 0.0) -> bool:
        px, py = validate_point(x, y)
        _validate_hold(hold)
        if self._held_mouse is not None:
            self._release_mouse()
        if self.emergency_pressed():
            self.last_click_result = "blocked:emergency"
            return False
        if not self.perms.get("accessibility", False):
            raise NativePermissionError(_ACCESSIBILITY_HELP)
        validate_point(px, py, self.screens)
        if not self.is_frontmost:
            self.last_click_result = "blocked:not-frontmost"
            return False
        if self.target_window is not None and not self.target_window.contains_point(px, py):
            self.last_click_result = "blocked:point-not-in-target-window"
            return False
        self.mouse_events.append(("down", px, py))
        self._held_mouse = (px, py)
        self.mouse_events.append(("up", px, py))
        self._held_mouse = None
        self.clicks.append((px, py))
        self.last_click_result = "clicked"
        return True

    def press_mouse(self, x: float, y: float) -> None:
        """Test helper: simulate a mouse-down with no mouse-up."""
        px, py = validate_point(x, y)
        self.mouse_events.append(("down", px, py))
        self._held_mouse = (px, py)

    def _release_mouse(self) -> None:
        if self._held_mouse is not None:
            self.mouse_events.append(("up", *self._held_mouse))
            self._held_mouse = None

    @property
    def held_mouse(self) -> tuple[float, float] | None:
        return self._held_mouse

    def release_all(self) -> None:
        self._release_mouse()
        for d in sorted(self._held, key=lambda d: d.value):
            self.events.append(("up", d))
        self._held.clear()
        self.released += 1

    @property
    def held_keys(self) -> frozenset[Direction]:
        return frozenset(self._held)

    def emergency_pressed(self) -> bool:
        if self._latched:
            return True
        if self.escape_down and self.latch_emergency:
            self._latched = True
        return self.escape_down

    def clear_emergency(self) -> None:
        self._latched = False

    def permissions(self) -> dict[str, bool]:
        return dict(self.perms)

    def request_permissions(self) -> dict[str, bool]:
        return dict(self.perms)

    def displays(self) -> list[Rect]:
        return list(self.screens)

    def close(self) -> None:
        self.release_all()

    def __enter__(self) -> DryRunIO:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
