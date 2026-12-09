"""Arena Bot entry point used by the macOS app bundle.

Also works from a source checkout: ``python release/launcher/arena_bot_main.py --version``
(run it from the repository root, or put the root on PYTHONPATH).

Extra flags handled here, before any Qt code is imported:
  --version      print "Arena Bot <version>" and exit
  --self-check   import every runtime dependency and the UI module (no window, no capture, no input),
                 then exit 0/1
All other arguments go to ``arena_bot.simple_ui``.
"""
from __future__ import annotations

import os
import site
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent          # <bundle>/Contents/Resources/app in the .app
APP_NAME = 'Arena Bot'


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


def _self_check() -> int:
    import importlib
    import platform
    failures = 0
    print(f'{APP_NAME} {_version()} self-check')
    print(f'  python      {platform.python_version()} ({sys.executable})')
    for name in ('numpy', 'cv2', 'PIL', 'PySide6', 'PySide6.QtCore', 'PySide6.QtGui', 'PySide6.QtWidgets',
                 'objc', 'Quartz', 'AppKit', 'Vision', 'arena_bot', 'arena_bot.simple_ui'):
        try:
            mod = importlib.import_module(name)
            ver = getattr(mod, '__version__', '') or ''
            print(f'  ok   {name:<18} {ver}')
        except Exception as exc:              # report every failure, not just the first
            failures += 1
            print(f'  FAIL {name:<18} {type(exc).__name__}: {exc}')
    try:
        from PySide6.QtCore import QLibraryInfo
        plugins = Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath))
        cocoa = plugins / 'platforms' / 'libqcocoa.dylib'
        print(f'  {"ok  " if cocoa.exists() else "FAIL"} Qt cocoa platform plugin')
        failures += 0 if cocoa.exists() else 1
    except Exception as exc:
        failures += 1
        print(f'  FAIL Qt plugin lookup: {exc}')
    profiles = HERE / 'profiles'
    if profiles.is_dir():
        print(f'  ok   profiles: {", ".join(sorted(p.name for p in profiles.glob("*.json")))}')
    print('self-check', 'passed' if failures == 0 else f'FAILED ({failures})')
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
    """Finder/Dock launches have no terminal; keep stderr in ~/Library/Logs/ArenaBot/app.log."""
    if os.environ.get('ARENA_BOT_LOG', '1') == '0':
        return
    try:
        if sys.stderr is not None and sys.stderr.isatty():
            return
        log_dir = Path.home() / 'Library' / 'Logs' / 'ArenaBot'
        log_dir.mkdir(parents=True, exist_ok=True)
        log = open(log_dir / 'app.log', 'a', buffering=1, encoding='utf-8')
        sys.stdout = sys.stderr = log
    except OSError:
        pass


def main() -> int:
    _setup_paths()
    args = [a for a in sys.argv[1:] if not a.startswith('-psn_')]   # old LaunchServices argument
    if '--version' in args:
        print(f'{APP_NAME} {_version()}')
        return 0
    if '--self-check' in args:
        return _self_check()
    _log_to_file_when_detached()
    sys.argv = [sys.argv[0], *_resolve_profile(args)]
    from arena_bot.simple_ui import main as ui_main
    return int(ui_main() or 0)


if __name__ == '__main__':
    raise SystemExit(main())
