"""Platform-independent pieces of the desktop I/O layer.

Every backend (macOS, Windows, Linux X11) and the in-memory :class:`DryRunIO`
share these definitions: the error types, the :class:`Rect` geometry, ROI and
click-point validation, the resampling helper that maps a pixel capture back to
desktop units, and the :class:`NativeIO` protocol the controller depends on.

Nothing here imports an OS API.
"""
from __future__ import annotations

import math
import numbers
import operator
from dataclasses import dataclass, field
from typing import Any, Iterable, Protocol, Sequence

import numpy as np

from ..model import Direction

__all__ = [
    "DryRunIO",
    "HeldMouse",
    "InvalidPointError",
    "InvalidROIError",
    "NativeError",
    "NativeIO",
    "NativePermissionError",
    "NativeUnavailableError",
    "Rect",
    "WindowInfo",
    "validate_point",
    "validate_roi",
]

ROI = tuple[int, int, int, int]

_MAX_ROI_SIDE = 16384  # Larger than any display; catches unit mix-ups.
_MAX_CLICK_HOLD = 0.5  # Seconds between mouse-down and mouse-up, at most.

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



@dataclass(frozen=True)
class WindowInfo:
    """One on-screen top-level window, as the backends enumerate it (front to back).

    ``bounds`` is in desktop units (the same space as capture ROIs and click
    points). ``z`` is the position in the front-to-back list (0 = frontmost).
    ``layer`` is 0 for normal application windows; anything else (always-on-top,
    panels, docks, tooltips) is non-zero and is ignored by the frontmost checks.
    ``owner`` is the process name (macOS: bundle id when known), ``wm_class``
    the window class (Windows class name, X11 ``WM_CLASS`` class part).
    """

    window_id: int
    title: str
    owner_pid: int
    owner: str
    bounds: Rect
    z: int = 0
    layer: int = 0
    wm_class: str = ""
    instance: str = ""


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


# --------------------------------------------------------------------------- interface

class NativeIO(Protocol):
    """The I/O surface the controller depends on."""

    target_bundle: str

    def capture(self, roi: tuple[int, int, int, int]) -> np.ndarray: ...
    def frontmost(self) -> bool: ...
    def tap(self, direction: Direction, hold: float = 0.0) -> bool: ...
    def click(self, x: float, y: float) -> bool: ...
    def release_all(self) -> None: ...
    def emergency_pressed(self) -> bool: ...
    def permissions(self) -> dict[str, bool]: ...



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

    def tap(self, direction: Direction, hold: float = 0.0) -> bool:
        """Dry-run tap. ``hold`` > 0 leaves the key down (like the real timer before it fires);
        the next tap releases it first, and ``holds`` records every hold."""
        direction = Direction(direction)
        if self.emergency_pressed():
            return False
        if not self.perms.get("accessibility", False):
            raise NativePermissionError(_ACCESSIBILITY_HELP)
        if not self.is_frontmost:
            return False
        held_by_hold = getattr(self, "_hold_keys", set())
        for other in sorted(held_by_hold & self._held, key=lambda d: d.value):
            self.events.append(("up", other))
            self._held.discard(other)
        held_by_hold.clear()
        self.events.append(("down", direction))
        self._held.add(direction)
        if not hasattr(self, "holds"):
            self.holds = []
        self.holds.append(float(hold or 0.0))
        if not hold:
            self.events.append(("up", direction))
            self._held.discard(direction)
        else:
            held_by_hold.add(direction)
            self._hold_keys = held_by_hold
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
