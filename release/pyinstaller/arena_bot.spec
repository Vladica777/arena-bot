# PyInstaller spec for the Windows and Linux builds (one-folder). Also builds on macOS as a smoke
# test of the spec; the macOS release itself is the app bundle from release/build_app.sh.
#
#   pyinstaller --noconfirm --clean --distpath dist/pyinstaller --workpath build/pyinstaller \
#       release/pyinstaller/arena_bot.spec
#
# Result: dist/pyinstaller/ArenaBot/ (ArenaBot.exe or ArenaBot plus an _internal/ folder).
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata

ROOT = Path(SPECPATH).resolve().parents[1]
sys.path.insert(0, str(ROOT))

NAME = 'ArenaBot'
WINDOWS = sys.platform == 'win32'
MACOS = sys.platform == 'darwin'

datas = [
    (str(ROOT / 'profiles'), 'profiles'),
    (str(ROOT / 'LICENSE'), '.'),
    (str(ROOT / 'THIRD_PARTY_NOTICES.md'), '.'),
]
datas += [(str(p), 'arena_bot') for p in sorted((ROOT / 'arena_bot').glob('*.html'))]
datas += [(str(ROOT / 'arena_bot' / 'vendor' / 'montecarlo_pacman' / n), 'arena_bot/vendor/montecarlo_pacman')
          for n in ('LICENSE', 'NOTICE')]
binaries = []
# arena_bot imports most of its modules lazily inside functions; list them all.
hiddenimports = collect_submodules('arena_bot')


def add_package(name):
    """Bundle a package with its data files and native libraries, if it is installed."""
    global datas, binaries, hiddenimports
    try:
        d, b, h = collect_all(name)
    except Exception:
        return
    datas += d
    binaries += b
    hiddenimports += h


if WINDOWS:
    for pkg in ('winrt', 'mss', 'pytesseract'):
        add_package(pkg)
elif MACOS:
    hiddenimports += ['Quartz', 'AppKit', 'Foundation', 'Vision', 'objc']
else:
    # python-xlib loads its protocol extensions by name; mss picks its X11 backend at run time.
    for pkg in ('Xlib', 'mss', 'pytesseract'):
        add_package(pkg)

# Package metadata carries the license texts (dist-info/licenses/ in current wheels).
for dist in ('numpy', 'opencv-python-headless', 'pillow', 'PySide6-Essentials', 'shiboken6', 'mss', 'pytesseract',
             'python-xlib', 'six', 'packaging', 'typing-extensions', 'winrt-runtime'):
    try:
        datas += copy_metadata(dist)
    except Exception:
        pass

icon = None
if WINDOWS:
    ico = ROOT / 'assets' / 'ArenaBot.ico'      # rendered by release/make_icons.py
    if not ico.exists():
        ico = ROOT / 'build' / 'ArenaBot.ico'
        from PIL import Image
        ico.parent.mkdir(parents=True, exist_ok=True)
        Image.open(ROOT / 'assets' / 'icon-256.png').save(
            ico, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    icon = str(ico)
elif MACOS:
    icon = str(ROOT / 'assets' / 'ArenaBot.icns')

a = Analysis(
    [str(ROOT / 'release' / 'launcher' / 'arena_bot_main.py')],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=['tkinter', 'PySide6.QtNetwork', 'PySide6.QtQml', 'PySide6.QtQuick',
              'PySide6.QtWebEngineCore', 'PySide6.QtWebEngineWidgets', 'PySide6.QtOpenGL'],
    noarchive=False,
    # python-xlib is LGPL: ship it as plain .py files in _internal/Xlib so that it can be replaced.
    module_collection_mode={'Xlib': 'py'},
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=NAME,
    console=False,
    icon=icon,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name=NAME)
