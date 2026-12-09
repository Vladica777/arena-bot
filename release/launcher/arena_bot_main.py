"""Arena Bot entry point used by the macOS app bundle and by the Windows/Linux PyInstaller builds.

Also works from a source checkout: ``python release/launcher/arena_bot_main.py --version``
(run it from the repository root, or put the root on PYTHONPATH).

Extra flags handled here, before any Qt code is imported:
  --version      print "Arena Bot <version>" and exit
  --self-check   import every runtime dependency and the UI module (no window, no capture, no input),
                 then exit 0/1
All other arguments go to ``arena_bot.simple_ui``.

A windowed Windows build has no console: set ARENA_BOT_REPORT=<file> to get the --version / --self-check
output in that file.
"""
from __future__ import annotations

import os
import site
import sys
from pathlib import Path

# <bundle>/Contents/Resources/app in the .app; the unpacked bundle directory in a PyInstaller build
HERE = Path(getattr(sys, '_MEIPASS', None) or Path(__file__).resolve().parent)
APP_NAME = 'Arena Bot'
# Read by arena_bot.decision_rec: the decision recorder is on by default in the app (ARENA_REC=0 turns it off).
ARENA_BOT_APP = True

# Modules each platform needs (import failures fail the self-check), and optional ones (reported only).
REQUIRED = ('numpy', 'cv2', 'PIL', 'PySide6', 'PySide6.QtCore', 'PySide6.QtGui', 'PySide6.QtWidgets')
REQUIRED_BY_OS = {
    'darwin': ('objc', 'Quartz', 'AppKit', 'Vision'),
    'win32': ('mss',),
    'linux': ('mss', 'Xlib', 'Xlib.ext.xtest'),
}
OPTIONAL_BY_OS = {
    'win32': ('winrt.windows.media.ocr', 'winrt.windows.graphics.imaging', 'winrt.windows.storage.streams',
              'winrt.windows.globalization', 'winrt.windows.foundation.collections', 'pytesseract'),
    'linux': ('pytesseract',),
}
QT_PLATFORM_PLUGIN = {'darwin': 'libqcocoa.dylib', 'win32': 'qwindows.dll', 'linux': 'libqxcb.so'}


def _os_key() -> str:
    return 'linux' if sys.platform.startswith('linux') else sys.platform


def _out():
    """Where --version/--self-check print: stdout, or $ARENA_BOT_REPORT (windowed builds have no stdout)."""
    path = os.environ.get('ARENA_BOT_REPORT')
    if path:
        return open(path, 'w', encoding='utf-8')
    return sys.stdout


def _setup_paths() -> None:
    bundled = HERE.parent / 'site-packages'
    if bundled.is_dir():
        site.addsitedir(str(bundled))           # also processes .pth files
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))


def _version() -> str:
    try:
        from arena_bot import appinfo           # no Qt imports in appinfo
        return str(appinfo.APP_VERSION)
    except Exception:
        pass
    try:
        import arena_bot
        for attr in ('APP_VERSION', '__version__', 'VERSION'):
            value = getattr(arena_bot, attr, None)
            if value:
                return str(value)
    except Exception:
        pass
    return 'unknown'


def _self_check(out) -> int:
    import importlib
    import platform
    failures = 0
    say = lambda text: print(text, file=out)     # noqa: E731
    say(f'{APP_NAME} {_version()} self-check')
    say(f'  python      {platform.python_version()} ({sys.executable})')
    key = _os_key()
    required = (*REQUIRED, *REQUIRED_BY_OS.get(key, ()), 'arena_bot', 'arena_bot.platform', 'arena_bot.simple_ui')
    for name in required:
        try:
            mod = importlib.import_module(name)
            ver = getattr(mod, '__version__', '') or ''
            say(f'  ok   {name:<18} {ver}')
        except Exception as exc:              # report every failure, not just the first
            failures += 1
            say(f'  FAIL {name:<18} {type(exc).__name__}: {exc}')
    for name in OPTIONAL_BY_OS.get(key, ()):
        try:
            importlib.import_module(name)
            say(f'  ok   {name:<18} (optional)')
        except Exception as exc:
            say(f'  --   {name:<18} (optional) {type(exc).__name__}: {exc}')
    plugin = QT_PLATFORM_PLUGIN.get(key)
    if plugin:
        try:
            from PySide6.QtCore import QCoreApplication, QLibraryInfo
            dirs = [Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath))]
            dirs += [Path(p) for p in QCoreApplication.libraryPaths()]
            found = any((d / 'platforms' / plugin).exists() for d in dirs)
            say(f'  {"ok  " if found else "FAIL"} Qt {plugin} platform plugin')
            failures += 0 if found else 1
        except Exception as exc:
            failures += 1
            say(f'  FAIL Qt plugin lookup: {exc}')
    try:
        from arena_bot import platform as plat
        say(f'  info desktop backend: {plat.backend_name()}')
    except Exception as exc:
        say(f'  info desktop backend: unavailable ({exc})')
    profiles = HERE / 'profiles'
    if profiles.is_dir():
        say(f'  ok   profiles: {", ".join(sorted(p.name for p in profiles.glob("*.json")))}')
    say('self-check ' + ('passed' if failures == 0 else f'FAILED ({failures})'))
    return 0 if failures == 0 else 1


def _resolve_profile(args: list[str]) -> list[str]:
    """Let ``--profile profiles/x.json`` work from any working directory."""
    out = list(args)
    for i, arg in enumerate(out):
        value = None
        if arg == '--profile' and i + 1 < len(out):
            value, slot = out[i + 1], i + 1
        elif arg.startswith('--profile='):
            value, slot = arg.split('=', 1)[1], i
        if value and not os.path.isabs(value) and not os.path.exists(value) and (HERE / value).exists():
            fixed = str(HERE / value)
            out[slot] = fixed if slot != i else f'--profile={fixed}'
    return out


def _log_to_file_when_detached() -> None:
    """Finder/Dock/Start-menu launches have no terminal; keep stderr in <log dir>/app.log
    (macOS ``~/Library/Logs/ArenaBot``, see ``arena_bot.platform.paths``)."""
    if os.environ.get('ARENA_BOT_LOG', '1') == '0':
        return
    try:
        if sys.stderr is not None and sys.stderr.isatty():
            return
        from arena_bot.platform.paths import log_dir as platform_log_dir
        log_dir = platform_log_dir()
        log_dir.mkdir(parents=True, exist_ok=True)
        log = open(log_dir / 'app.log', 'a', buffering=1, encoding='utf-8')
        sys.stdout = sys.stderr = log
    except (OSError, ImportError):
        pass


def main() -> int:
    _setup_paths()
    args = [a for a in sys.argv[1:] if not a.startswith('-psn_')]   # old LaunchServices argument
    if '--version' in args:
        out = _out()
        print(f'{APP_NAME} {_version()}', file=out)
        return 0
    if '--self-check' in args:
        os.environ['ARENA_REC'] = '0'          # importing the UI must not start a recorder here
        out = _out()
        try:
            return _self_check(out)
        finally:
            if out is not sys.stdout:
                out.close()
    _log_to_file_when_detached()
    sys.argv = [sys.argv[0], *_resolve_profile(args)]
    from arena_bot.simple_ui import main as ui_main
    return int(ui_main() or 0)


if __name__ == '__main__':
    raise SystemExit(main())
