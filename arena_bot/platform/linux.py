"""Linux backend: X11 only (capture with ``mss``, windows via EWMH, keys and clicks via XTEST).

Window information comes from the window manager's EWMH properties on the root
window: ``_NET_ACTIVE_WINDOW`` (focused window), ``_NET_CLIENT_LIST_STACKING``
(stacking order, bottom to top), and per window ``WM_CLASS``, ``_NET_WM_PID``,
``_NET_WM_NAME``, ``_NET_WM_STATE`` and ``_NET_WM_WINDOW_TYPE``. Input is
injected with the XTEST extension, the same mechanism ``xdotool`` uses.

Target windows are Chrome/Chromium/Edge windows by ``WM_CLASS`` class
(``Google-chrome``, ``Chromium``, ``Chromium-browser``, ``Microsoft-edge``;
``$ARENA_BROWSERS`` overrides the list). Installed web apps (PWAs) keep the
browser's class and use an instance name ``crx_<app id>``, so they match too.

Wayland is not supported: a Wayland compositor does not let one client capture
the screen or send input to another client's window without a portal and user
consent for each session. :func:`session_type` detects it and
:class:`WaylandUnavailableIO` explains the options instead of pretending to
work. ``ydotool`` can inject input on Wayland, but there is no matching way to
read the screen and the window list, so it is not used.

Coordinates are X11 root-window pixels. ``python-xlib`` is pure Python; it is
imported only when the backend is first used, so this module imports anywhere.
"""
from __future__ import annotations

import os
import shutil
import sys
import threading
from typing import Any, Optional

from ..model import Direction
from .base import NativeUnavailableError, Rect, WindowInfo
from .generic import GuardedDesktopIO

__all__ = [
    "WAYLAND_HELP",
    "WaylandUnavailableIO",
    "X11DesktopIO",
    "XlibApi",
    "begin_activity",
    "end_activity",
    "reduce_motion",
    "session_type",
]

ARROW_KEYSYMS: dict[Direction, str] = {
    Direction.UP: "Up",
    Direction.DOWN: "Down",
    Direction.LEFT: "Left",
    Direction.RIGHT: "Right",
}

# Window "layers" (only 0 counts for the frontmost/top-window checks, as on macOS).
LAYER_NORMAL, LAYER_ABOVE, LAYER_PANEL, LAYER_DOCK = 0, 3, 19, 25
_TYPE_LAYERS = {
    "_NET_WM_WINDOW_TYPE_DOCK": LAYER_DOCK,
    "_NET_WM_WINDOW_TYPE_TOOLBAR": LAYER_PANEL,
    "_NET_WM_WINDOW_TYPE_MENU": LAYER_PANEL,
    "_NET_WM_WINDOW_TYPE_UTILITY": LAYER_PANEL,
    "_NET_WM_WINDOW_TYPE_SPLASH": LAYER_PANEL,
    "_NET_WM_WINDOW_TYPE_DROPDOWN_MENU": LAYER_PANEL,
    "_NET_WM_WINDOW_TYPE_POPUP_MENU": LAYER_PANEL,
    "_NET_WM_WINDOW_TYPE_TOOLTIP": LAYER_PANEL,
    "_NET_WM_WINDOW_TYPE_NOTIFICATION": LAYER_PANEL,
    "_NET_WM_WINDOW_TYPE_COMBO": LAYER_PANEL,
    "_NET_WM_WINDOW_TYPE_DND": LAYER_PANEL,
}
_SKIP_TYPES = frozenset({"_NET_WM_WINDOW_TYPE_DESKTOP"})
_BROWSER_COMMS = frozenset({"chrome", "chromium", "chromium-browse", "chromium-browser", "msedge"})

WAYLAND_HELP = (
    "Arena Bot needs an X11 session on Linux. Under Wayland the compositor does not let one "
    "application capture the screen or send keys and clicks to another application's window. "
    "Log out and pick an X11/Xorg session at the login screen (for example \"Ubuntu on Xorg\" or "
    "\"Plasma (X11)\"), then start Arena Bot again. Experimental: run the browser under XWayland "
    "(google-chrome --ozone-platform=x11) and start Arena Bot with ARENA_FORCE_X11=1; whether the "
    "screen can be captured then depends on the compositor."
)


def session_type(environ: Optional[dict] = None) -> str:
    """``"x11"``, ``"wayland"`` or ``"none"`` (no display server). ``ARENA_FORCE_X11=1`` selects X11
    (XWayland) inside a Wayland session when ``DISPLAY`` is set."""
    env = os.environ if environ is None else environ
    has_x = bool(env.get("DISPLAY"))
    wayland = env.get("XDG_SESSION_TYPE", "").lower() == "wayland" or bool(env.get("WAYLAND_DISPLAY"))
    if wayland:
        return "x11" if has_x and env.get("ARENA_FORCE_X11") == "1" else "wayland"
    return "x11" if has_x else "none"


def wayland_help(environ: Optional[dict] = None) -> str:
    text = WAYLAND_HELP
    if shutil.which("ydotool"):
        text += (" (ydotool is installed: it can send keys on Wayland, but Arena Bot also has to read the "
                 "screen and the window list, which Wayland does not allow, so it is not used.)")
    return text


class WaylandUnavailableIO:
    """Stand-in backend for a Wayland session: constructing it raises a clear :class:`NativeUnavailableError`."""

    platform_name = "wayland"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NativeUnavailableError(wayland_help())


class XlibApi:
    """``python-xlib`` calls used by :class:`X11DesktopIO`; plain Python values in and out. One display
    connection, serialised by a lock (``python-xlib`` connections are not thread-safe)."""

    def __init__(self, display_name: Optional[str] = None) -> None:
        try:
            from Xlib import X, XK, display as xdisplay, error as xerror  # type: ignore[import-not-found]
            import Xlib.ext.xtest  # type: ignore[import-not-found]  # noqa: F401  (fails early without XTEST support)
            from Xlib.protocol import event as xevent  # type: ignore[import-not-found]
        except ImportError as exc:
            raise NativeUnavailableError("the X11 backend needs python-xlib (pip install python-xlib)") from exc
        try:
            self.d = xdisplay.Display(display_name)
        except Exception as exc:
            raise NativeUnavailableError(f"cannot open the X11 display {display_name or os.environ.get('DISPLAY')!r}: {exc}") from exc
        self.X, self.XK, self.xerror, self.xevent = X, XK, xerror, xevent
        self.root = self.d.screen().root
        self._lock = threading.RLock()
        self._atoms: dict[str, int] = {}
        self._atom_names: dict[int, str] = {}
        self._keycodes: dict[str, int] = {}
        self.has_xtest = bool(self.d.has_extension("XTEST"))
        self.has_randr = bool(self.d.has_extension("RANDR"))

    def atom(self, name: str) -> int:
        a = self._atoms.get(name)
        if a is None:
            a = self._atoms[name] = self.d.intern_atom(name)
            self._atom_names[a] = name
        return a

    def atom_name(self, a: int) -> str:
        name = self._atom_names.get(a)
        if name is None:
            try:
                name = self.d.get_atom_name(a)
            except Exception:
                name = ""
            self._atom_names[a] = name
        return name

    def _prop(self, window: Any, name: str, kind: Any = None) -> Any:
        try:
            p = window.get_full_property(self.atom(name), self.X.AnyPropertyType if kind is None else kind)
        except Exception:
            return None
        return None if p is None else p.value

    def _window(self, wid: int) -> Any:
        return self.d.create_resource_object("window", int(wid))

    # -- screens -------------------------------------------------------------------------------------
    def monitors(self) -> list[tuple[int, int, int, int]]:
        with self._lock:
            if self.has_randr:
                try:
                    reply = self.root.xrandr_get_monitors(is_active=True)
                    mons = [(m.x, m.y, m.width_in_pixels, m.height_in_pixels) for m in reply.monitors]
                    if mons:
                        return mons
                except Exception:
                    pass
            g = self.root.get_geometry()
            return [(0, 0, int(g.width), int(g.height))]

    def xft_dpi(self) -> Optional[float]:
        with self._lock:
            raw = self._prop(self.root, "RESOURCE_MANAGER", self.X.AnyPropertyType)
        if raw is None:
            return None
        text = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
        for line in text.splitlines():
            if line.startswith("Xft.dpi:"):
                try:
                    return float(line.split(":", 1)[1].strip())
                except ValueError:
                    return None
        return None

    # -- windows -------------------------------------------------------------------------------------
    def active_window(self) -> int:
        with self._lock:
            value = self._prop(self.root, "_NET_ACTIVE_WINDOW")
        return int(value[0]) if value is not None and len(value) and value[0] else 0

    def stacking(self) -> list[int]:
        """Managed client windows, front to back."""
        with self._lock:
            value = self._prop(self.root, "_NET_CLIENT_LIST_STACKING")
            if value is None:
                value = self._prop(self.root, "_NET_CLIENT_LIST")
        return [int(w) for w in reversed(list(value or ()))]

    def current_desktop(self) -> Optional[int]:
        with self._lock:
            value = self._prop(self.root, "_NET_CURRENT_DESKTOP")
        return int(value[0]) if value is not None and len(value) else None

    def window(self, wid: int) -> Optional[dict]:
        """Plain description of client window ``wid`` or None if it is gone/unmapped."""
        with self._lock:
            try:
                w = self._window(wid)
                attrs = w.get_attributes()
                geo = w.get_geometry()
                origin = self.root.translate_coords(w, 0, 0)    # w's (0, 0) in root coordinates
            except Exception:
                return None
            states = [self.atom_name(a) for a in (self._prop(w, "_NET_WM_STATE") or ())]
            types = [self.atom_name(a) for a in (self._prop(w, "_NET_WM_WINDOW_TYPE") or ())]
            pid = self._prop(w, "_NET_WM_PID")
            desktop = self._prop(w, "_NET_WM_DESKTOP")
            name = self._prop(w, "_NET_WM_NAME", self.atom("UTF8_STRING"))
            if name is None:
                name = self._prop(w, "WM_NAME")
            try:
                cls = w.get_wm_class() or ("", "")
            except Exception:
                cls = ("", "")
        if isinstance(name, (bytes, bytearray)):
            name = name.decode("utf-8", "replace")
        return {
            "id": int(wid),
            "viewable": attrs.map_state == self.X.IsViewable,
            "x": int(origin.x), "y": int(origin.y), "width": int(geo.width), "height": int(geo.height),
            "states": states, "types": types,
            "pid": int(pid[0]) if pid is not None and len(pid) else 0,
            "desktop": int(desktop[0]) if desktop is not None and len(desktop) else None,
            "title": str(name or ""),
            "instance": str(cls[0] or ""), "class": str(cls[1] or ""),
        }

    def activate(self, wid: int) -> bool:
        with self._lock:
            try:
                ev = self.xevent.ClientMessage(window=self._window(wid), client_type=self.atom("_NET_ACTIVE_WINDOW"),
                                               data=(32, [2, self.X.CurrentTime, 0, 0, 0]))
                self.root.send_event(ev, event_mask=self.X.SubstructureRedirectMask | self.X.SubstructureNotifyMask)
                self.d.flush()
                return True
            except Exception:
                return False

    # -- input ---------------------------------------------------------------------------------------
    def keycode(self, keysym_name: str) -> int:
        kc = self._keycodes.get(keysym_name)
        if kc is None:
            kc = self._keycodes[keysym_name] = int(self.d.keysym_to_keycode(self.XK.string_to_keysym(keysym_name)))
        return kc

    def fake_keys(self, events: list[tuple[str, bool]]) -> None:
        from Xlib.ext import xtest  # type: ignore[import-not-found]
        with self._lock:
            for name, down in events:
                xtest.fake_input(self.d, self.X.KeyPress if down else self.X.KeyRelease, self.keycode(name))
            self.d.sync()

    def fake_mouse(self, x: int, y: int, down: bool) -> None:
        from Xlib.ext import xtest  # type: ignore[import-not-found]
        with self._lock:
            xtest.fake_input(self.d, self.X.MotionNotify, x=int(x), y=int(y))
            xtest.fake_input(self.d, self.X.ButtonPress if down else self.X.ButtonRelease, 1)
            self.d.sync()

    def key_pressed(self, keysym_name: str) -> bool:
        with self._lock:
            kc = self.keycode(keysym_name)
            keymap = self.d.query_keymap()
        return bool(kc and (keymap[kc // 8] >> (kc % 8)) & 1)


def _proc_comm(pid: int) -> str:
    try:
        with open(f"/proc/{int(pid)}/comm", encoding="utf-8", errors="replace") as fh:
            return fh.read().strip().lower()
    except OSError:
        return ""


class X11DesktopIO(GuardedDesktopIO):
    """X11 implementation of the desktop I/O interface (see :class:`GuardedDesktopIO`).

    ``api`` may be injected (tests); otherwise :class:`XlibApi` connects to ``$DISPLAY`` on first use."""

    platform_name = "x11"
    DEFAULT_TARGET = "google-chrome"
    DEFAULT_FAMILY = ("google-chrome", "chromium", "chromium-browser", "microsoft-edge")
    INPUT_HELP = (
        "The X server has no XTEST extension, so Arena Bot cannot send keys or clicks. XTEST is part of "
        "every standard Xorg server; check the server configuration, or that this is not a Wayland session."
    )

    def __init__(self, target_bundle: str | None = None, *, api: Any = None, comm: Any = None, **kwargs: Any) -> None:
        super().__init__(target_bundle, **kwargs)
        self._api = api
        self._comm = comm or _proc_comm

    @property
    def api(self) -> Any:
        if self._api is None:
            if sys.platform.startswith("linux") and session_type() == "wayland":
                raise NativeUnavailableError(wayland_help())
            self._api = XlibApi()
        return self._api

    def _info(self, wid: int, z: int = 0, *, desktop: Optional[int] = None, require_viewable: bool = True) -> WindowInfo | None:
        d = self.api.window(wid)
        if d is None or (require_viewable and not d["viewable"]):
            return None
        if "_NET_WM_STATE_HIDDEN" in d["states"] or any(t in _SKIP_TYPES for t in d["types"]):
            return None
        if desktop is not None and d["desktop"] not in (None, desktop, 0xFFFFFFFF):
            return None
        if d["width"] <= 0 or d["height"] <= 0:
            return None
        layer = LAYER_NORMAL
        for t in d["types"]:
            layer = max(layer, _TYPE_LAYERS.get(t, LAYER_NORMAL))
        if layer == LAYER_NORMAL and "_NET_WM_STATE_ABOVE" in d["states"]:
            layer = LAYER_ABOVE
        return WindowInfo(
            window_id=d["id"],
            title=d["title"],
            owner_pid=d["pid"],
            owner=self._comm(d["pid"]) if d["pid"] > 0 else "",
            bounds=Rect(float(d["x"]), float(d["y"]), float(d["width"]), float(d["height"])),
            z=z,
            layer=layer,
            wm_class=d["class"],
            instance=d["instance"],
        )

    # -- primitives ----------------------------------------------------------------------------------
    def _os_displays(self) -> list[Rect]:
        return [Rect(float(x), float(y), float(w), float(h)) for x, y, w, h in self.api.monitors() if w > 0 and h > 0]

    def _os_display_scale(self, rect: Rect) -> float:
        env = os.environ.get("ARENA_DISPLAY_SCALE")
        if env:
            try:
                return float(env)
            except ValueError:
                pass
        dpi = self.api.xft_dpi()
        return dpi / 96.0 if dpi else 1.0

    def _os_windows(self) -> Any:
        api = self.api
        desktop = api.current_desktop()
        z = 0
        for wid in api.stacking():
            info = self._info(wid, z, desktop=desktop)
            if info is not None:
                yield info
                z += 1

    def _os_foreground(self) -> WindowInfo | None:
        wid = self.api.active_window()
        return self._info(wid) if wid else None

    def _os_pid_is_target(self, pid: int) -> bool:
        return self._comm(pid) in _BROWSER_COMMS

    def _os_is_target(self, info: WindowInfo) -> bool:
        cls = (info.wm_class or "").lower()
        if not cls:
            return False
        return cls in self.browsers or any(cls.startswith(name + "-") for name in self.browsers)

    def _os_send_keys(self, events: list[tuple[Direction, bool]]) -> None:
        self.api.fake_keys([(ARROW_KEYSYMS[Direction(d)], down) for d, down in events])

    def _os_mouse(self, x: float, y: float, down: bool) -> None:
        self.api.fake_mouse(int(round(x)), int(round(y)), down)

    def _os_escape_down(self) -> bool:
        return bool(self.api.key_pressed("Escape"))

    def _os_activate(self, info: WindowInfo) -> bool:
        return bool(self.api.activate(info.window_id))

    def _os_input_ok(self) -> bool:
        return bool(self.api.has_xtest)


# --------------------------------------------------------------------------- keep-awake / settings

def begin_activity(reason: str = "Arena Bot is playing") -> Any:
    """No-op on X11: XTEST key events reset the screensaver idle timer while the bot plays, and there is
    no portable inhibit API without a D-Bus dependency."""
    return None


def end_activity(token: Any) -> None:
    return None


def reduce_motion() -> Optional[bool]:
    """Unknown on Linux (desktop-specific settings); the planner then uses its default."""
    return None
