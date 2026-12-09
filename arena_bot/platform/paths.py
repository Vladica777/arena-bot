"""Per-OS locations of the settings file and the local logs (no Qt, no OS API calls).

=========  ==============================================  ==========================================
OS         settings directory                              log directory
=========  ==============================================  ==========================================
macOS      ``~/Library/Application Support/ArenaBot``      ``~/Library/Logs/ArenaBot``
Windows    ``%APPDATA%\\ArenaBot``                          ``%LOCALAPPDATA%\\ArenaBot\\Logs``
Linux      ``$XDG_CONFIG_HOME/arena-bot`` (``~/.config``)  ``$XDG_STATE_HOME/arena-bot`` (``~/.local/state``)
=========  ==============================================  ==========================================

The environment overrides each module already honours (``ARENA_BOT_SETTINGS``,
``ARENA_BOT_LOCK``, ``ARENA_REC_DIR``, ...) still take precedence; these are only the defaults.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def _home() -> Path:
    return Path.home()


def _env_dir(name: str, fallback: Path) -> Path:
    value = os.environ.get(name)
    return Path(value) if value and os.path.isabs(value) else fallback


def settings_dir(platform: str | None = None) -> Path:
    plat = platform or sys.platform
    if plat == "darwin":
        return _home() / "Library" / "Application Support" / "ArenaBot"
    if plat == "win32":
        return _env_dir("APPDATA", _home() / "AppData" / "Roaming") / "ArenaBot"
    return _env_dir("XDG_CONFIG_HOME", _home() / ".config") / "arena-bot"


def log_dir(platform: str | None = None) -> Path:
    plat = platform or sys.platform
    if plat == "darwin":
        return _home() / "Library" / "Logs" / "ArenaBot"
    if plat == "win32":
        return _env_dir("LOCALAPPDATA", _home() / "AppData" / "Local") / "ArenaBot" / "Logs"
    return _env_dir("XDG_STATE_HOME", _home() / ".local" / "state") / "arena-bot"


__all__ = ["log_dir", "settings_dir"]
