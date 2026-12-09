"""Desktop platform layer: one interface, one backend per OS.

========================  ===============================================================
backend                   module
========================  ===============================================================
macOS                     :mod:`.macos` (Quartz capture, CGEvent input, Apple Vision OCR)
Windows                   :mod:`.windows` (mss/GDI capture, Win32 windows, SendInput)
Linux, X11 session        :mod:`.linux` (mss capture, EWMH windows, XTEST input)
Linux, Wayland session    not supported: a clear error explains the options
========================  ===============================================================

The interface every backend implements (``DesktopIO``):

* ``capture(roi, native=False)`` and ``displays()`` / ``display_scale(rect)``;
* ``windows()`` (title, owner, bounds, z-order), ``find_target_window(window_id)``;
* ``frontmost()`` / ``frontmost_target_pid()`` and ``focus_target()``;
* ``tap(direction)``, ``key_down`` / ``key_up``, ``click(x, y)``, ``release_all()``;
* ``emergency_pressed()`` (physical Escape), ``permissions()``.

Module-level helpers: :func:`create_io`, :func:`begin_activity` / :func:`end_activity`
(keep-awake while running), :func:`reduce_motion`, :func:`text_reader` (OCR) and
:mod:`.paths` (settings/log locations). Importing this package never imports an
OS framework; backends load their libraries on first use.
"""
from __future__ import annotations

import sys
from typing import Any, Optional

# Light on purpose: ``appinfo`` and the launcher import ``platform.paths`` with a bare interpreter (no numpy),
# so the shared types below and ``DesktopIO`` are resolved on first access (see ``__getattr__``).
_BASE_NAMES = frozenset({
    "DryRunIO", "InvalidPointError", "InvalidROIError", "NativeError", "NativeIO", "NativePermissionError",
    "NativeUnavailableError", "Rect", "WindowInfo",
})

__all__ = [
    "DesktopIO",
    "backend_name",
    "begin_activity",
    "create_io",
    "end_activity",
    "io_class",
    "reduce_motion",
    "text_reader",
]


def backend_name(platform: Optional[str] = None, environ: Optional[dict] = None) -> str:
    """``"macos"``, ``"windows"``, ``"x11"``, ``"wayland"`` or ``"unsupported"``."""
    plat = platform or sys.platform
    if plat == "darwin":
        return "macos"
    if plat == "win32":
        return "windows"
    if plat.startswith("linux") or plat.startswith("freebsd"):
        from .linux import session_type
        kind = session_type(environ)
        return kind if kind in ("x11", "wayland") else "unsupported"
    return "unsupported"


class UnsupportedIO:
    """Backend stand-in for an OS without a backend: constructing it raises :class:`NativeUnavailableError`."""

    platform_name = "unsupported"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        from .base import NativeUnavailableError
        raise NativeUnavailableError(
            f"no desktop backend for this system ({sys.platform!r}); Arena Bot supports macOS, Windows "
            "and Linux with an X11 session (start a graphical session and check $DISPLAY)")


def io_class(name: Optional[str] = None) -> type:
    """The desktop I/O class of backend ``name`` (default: this machine's)."""
    name = name or backend_name()
    if name == "macos":
        from .macos import DesktopIO as cls
    elif name == "windows":
        from .windows import WindowsDesktopIO as cls
    elif name == "x11":
        from .linux import X11DesktopIO as cls
    elif name == "wayland":
        from .linux import WaylandUnavailableIO as cls
    else:
        cls = UnsupportedIO
    return cls


def create_io(**kwargs: Any) -> Any:
    """A desktop I/O object for this machine (``DesktopIO(**kwargs)``)."""
    return io_class()(**kwargs)


def __getattr__(name: str) -> Any:
    # ``DesktopIO``: the desktop I/O class for this machine. On macOS this is
    # :class:`arena_bot.platform.macos.DesktopIO` (the same object as ``arena_bot.native.DesktopIO``).
    if name == "DesktopIO":
        cls = io_class()
        globals()["DesktopIO"] = cls
        return cls
    if name in _BASE_NAMES:
        from . import base
        return getattr(base, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _module(name: Optional[str] = None) -> Any:
    name = name or backend_name()
    if name == "macos":
        from . import macos as mod
    elif name == "windows":
        from . import windows as mod
    elif name in ("x11", "wayland"):
        from . import linux as mod
    else:
        mod = None
    return mod


def begin_activity(reason: str = "Arena Vision Bot is playing") -> Any:
    """Keep the bot responsive while it plays (macOS: opt out of App Nap; Windows: keep the system and
    display awake, 1 ms timers, no power throttling). Returns a token for :func:`end_activity` or None."""
    mod = _module()
    return None if mod is None else mod.begin_activity(reason)


def end_activity(token: Any) -> None:
    mod = _module()
    if mod is not None:
        mod.end_activity(token)


def reduce_motion() -> Optional[bool]:
    """The OS "reduce motion" setting that the browser maps to prefers-reduced-motion; None = unknown."""
    mod = _module()
    return None if mod is None else mod.reduce_motion()


def text_reader() -> Any:
    """The OCR reader for this OS (see :mod:`.ocr`)."""
    from .ocr import default_text_reader
    return default_text_reader()
