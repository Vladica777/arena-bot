#!/bin/zsh
# Build "Arena Bot.app": a self-contained macOS app bundle.
#
#   release/build_app.sh                       # source = repo root (arena_bot/ + profiles/)
#   release/build_app.sh --placeholder         # test the bundle with release/placeholder/
#   release/build_app.sh --source DIR --out DIR --version 1.0.0
#
# Layout of the result:
#   Contents/MacOS/ArenaBot           small C launcher that embeds Python (release/launcher/launcher.c)
#   Contents/Frameworks/libpython*.dylib  relocatable CPython (python-build-standalone, fetched with uv)
#   Contents/Resources/python/        its standard library (PYTHONHOME)
#   Contents/Resources/site-packages  wheels from requirements-lock.txt (PySide6 trimmed to Widgets)
#   Contents/Resources/app/           arena_bot/, profiles/, arena_bot_main.py
#   Contents/Resources/ArenaBot.icns
#
# Signing: ad-hoc by default (CODESIGN_IDENTITY="-"). With an ad-hoc signature macOS ties the
# Screen Recording / Accessibility grants to this exact build, so they must be granted again after
# every rebuild. Set CODESIGN_IDENTITY to a stable certificate (see README) to keep them across builds.
#
# Needs: Xcode command line tools (clang, codesign, iconutil) and uv. Network on the first run.
# Nothing is installed into any shared virtualenv; caches live in release/.cache (git-ignored).
set -euo pipefail

ROOT="${0:A:h:h}"
RELEASE="$ROOT/release"
PY_VERSION="${PY_VERSION:-3.14.7}"
BUNDLE_ID="${BUNDLE_ID:-io.github.iediot.arenabot}"
APP_NAME="Arena Bot"
EXE_NAME="ArenaBot"
MIN_MACOS="${MIN_MACOS:-13.0}"
IDENTITY="${CODESIGN_IDENTITY:--}"
SOURCE="$ROOT"
OUT="$ROOT/dist"
VERSION=""
PRUNE_QT=1

while (( $# )); do
  case "$1" in
    --placeholder) SOURCE="$RELEASE/placeholder" ;;
    --source) SOURCE="${2:A}"; shift ;;
    --out) OUT="${2:A}"; shift ;;
    --version) VERSION="$2"; shift ;;
    --no-prune) PRUNE_QT=0 ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

say() { print -P "%F{cyan}==>%f $*"; }
die() { print -P "%F{red}error:%f $*" >&2; exit 1; }
NICE=(nice -n 20)

[[ -f "$SOURCE/arena_bot/__init__.py" ]] || die "no arena_bot package in $SOURCE (use --placeholder to test the bundle)"
command -v uv >/dev/null || die "uv is required (brew install uv)"
command -v clang >/dev/null || die "clang is required (xcode-select --install)"
[[ "$(uname -m)" == arm64 ]] || say "warning: building on $(uname -m); the bundle targets this architecture only"

# ---------------------------------------------------------------- Python runtime
export UV_PYTHON_INSTALL_DIR="$RELEASE/.cache/python"
say "Python $PY_VERSION (python-build-standalone via uv)"
$NICE uv python install -q "$PY_VERSION"
PYROOT="$(ls -d "$UV_PYTHON_INSTALL_DIR"/cpython-"$PY_VERSION"-macos-* 2>/dev/null | head -1)"
[[ -x "$PYROOT/bin/python3" ]] || die "Python $PY_VERSION not found under $UV_PYTHON_INSTALL_DIR"
PYXY="${PY_VERSION%.*}"                      # 3.14
BUILD_PY="$PYROOT/bin/python$PYXY"

# ---------------------------------------------------------------- version
if [[ -z "$VERSION" ]]; then
  VERSION="$("$BUILD_PY" -I -c '
import sys; sys.path.insert(0, sys.argv[1])
try:
    from arena_bot import appinfo; v = appinfo.APP_VERSION
except Exception:
    import arena_bot; v = getattr(arena_bot, "APP_VERSION", None) or getattr(arena_bot, "__version__", "0.0")
print(v)' "$SOURCE")"
fi
# CFBundleShortVersionString wants up to three numeric parts
SHORT_VERSION="$(print -r -- "$VERSION" | sed -E 's/[^0-9.].*$//; s/\.$//')"
[[ -n "$SHORT_VERSION" ]] || SHORT_VERSION="0.0"
parts=(${(s:.:)SHORT_VERSION}); while (( ${#parts} < 3 )); do parts+=(0); done
SHORT_VERSION="${(j:.:)parts[1,3]}"
say "version $VERSION (bundle $SHORT_VERSION), source ${SOURCE/#$HOME/~}"

# ---------------------------------------------------------------- staging bundle
BUILD="$ROOT/build"
APP="$BUILD/$APP_NAME.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources/app" "$APP/Contents/Resources/python/lib" "$APP/Contents/Frameworks"
C="$APP/Contents"

say "copying the Python runtime"
# Only Mach-O code may live in Contents/Frameworks (codesign rule), so the stdlib goes to Resources.
FW="$C/Frameworks"
PYHOME="$C/Resources/python"
cp "$PYROOT/lib/libpython$PYXY.dylib" "$FW/"
rsync -a --exclude '__pycache__' --exclude 'site-packages' --exclude 'test' --exclude 'tests' \
  --exclude 'idlelib' --exclude 'tkinter' --exclude 'turtledemo' --exclude 'ensurepip' \
  --exclude 'config-*-darwin' --exclude '_tkinter*.so' --exclude 'turtle.py' \
  "$PYROOT/lib/python$PYXY/" "$PYHOME/lib/python$PYXY/"
mkdir -p "$PYHOME/lib/python$PYXY/site-packages"
# uv writes its install location into _sysconfigdata; point it at the bundle instead
for f in "$PYHOME/lib/python$PYXY"/_sysconfigdata_*.py(N); do
  PYROOT_RE="${PYROOT//\//\\/}"
  sed -i '' "s/${PYROOT_RE}/\/Applications\/Arena Bot.app\/Contents\/Resources\/python/g" "$f"
done
install_name_tool -id "@rpath/libpython$PYXY.dylib" "$FW/libpython$PYXY.dylib" 2>/dev/null

say "installing dependencies from requirements-lock.txt"
SITE="$C/Resources/site-packages"
$NICE uv pip install -q --python "$BUILD_PY" --only-binary :all: --no-compile \
  --target "$SITE" -r "$ROOT/requirements-lock.txt"
rm -rf "$SITE/bin"

if (( PRUNE_QT )); then
  say "trimming PySide6 to QtCore/QtGui/QtWidgets"
  "$BUILD_PY" -I "$RELEASE/prune_pyside6.py" "$SITE/PySide6"
fi

ARCH="$(uname -m)"
say "thinning universal binaries to $ARCH"
# Many wheels ship x86_64+arm64; the bundle runs one architecture (its Python is single-arch).
# Thinning breaks the wheel's signature; the signing step below re-signs those files.
find "$C" -type f \( -name '*.so' -o -name '*.dylib' -o -perm -u+x \) -print0 \
  | xargs -0 file | grep 'universal binary' | cut -d: -f1 | sort -u | while IFS= read -r f; do
  if lipo -archs "$f" 2>/dev/null | tr ' ' '\n' | grep -qx "$ARCH"; then
    lipo -thin "$ARCH" "$f" -output "$f.thin" && mv "$f.thin" "$f"
  fi
done

say "copying the application"
rsync -a --exclude '__pycache__' --exclude '*.pyc' --exclude '.DS_Store' "$SOURCE/arena_bot" "$C/Resources/app/"
[[ -d "$SOURCE/profiles" ]] && rsync -a --exclude '.DS_Store' "$SOURCE/profiles" "$C/Resources/app/"
cp "$RELEASE/launcher/arena_bot_main.py" "$C/Resources/app/"
[[ -f "$ROOT/LICENSE" ]] && cp "$ROOT/LICENSE" "$C/Resources/LICENSE"
[[ -f "$ROOT/THIRD_PARTY_NOTICES.md" ]] && cp "$ROOT/THIRD_PARTY_NOTICES.md" "$C/Resources/"
cp "$ROOT/assets/ArenaBot.icns" "$C/Resources/ArenaBot.icns"

say "precompiling bytecode"
# unchecked-hash .pyc files stay valid whatever the file times are after zip/copy
for d in "$PYHOME/lib/python$PYXY" "$SITE" "$C/Resources/app"; do
  # -s/-p: record "/Applications/Arena Bot.app/..." in the .pyc files, not the build path
  $NICE "$BUILD_PY" -I -m compileall -q -j 1 --invalidation-mode unchecked-hash \
    -s "$BUILD" -p /Applications "$d" >/dev/null || true
done

say "compiling the launcher"
$NICE clang -O2 -Wall -Wextra -Wno-unused-parameter -arch "$(uname -m)" -mmacosx-version-min="$MIN_MACOS" \
  -I "$PYROOT/include/python$PYXY" "$RELEASE/launcher/launcher.c" \
  -L "$FW" -lpython"$PYXY" -Wl,-rpath,@executable_path/../Frameworks \
  -o "$C/MacOS/$EXE_NAME"

say "writing Info.plist"
YEAR="$(date +%Y)"
cat > "$C/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key><string>en</string>
  <key>CFBundleDisplayName</key><string>$APP_NAME</string>
  <key>CFBundleName</key><string>$APP_NAME</string>
  <key>CFBundleExecutable</key><string>$EXE_NAME</string>
  <key>CFBundleIconFile</key><string>ArenaBot</string>
  <key>CFBundleIdentifier</key><string>$BUNDLE_ID</string>
  <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$SHORT_VERSION</string>
  <key>CFBundleVersion</key><string>$SHORT_VERSION</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.utilities</string>
  <key>LSMinimumSystemVersion</key><string>$MIN_MACOS</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSSupportsAutomaticGraphicsSwitching</key><true/>
  <key>NSPrincipalClass</key><string>NSApplication</string>
  <key>NSHumanReadableCopyright</key><string>Copyright © $YEAR iediot. MIT License.</string>
  <key>NSScreenCaptureUsageDescription</key>
  <string>Arena Bot reads the game area of your screen to see the board. Frames are analysed in memory and never uploaded.</string>
</dict>
</plist>
PLIST
plutil -lint "$C/Info.plist" >/dev/null
print -n 'APPL????' > "$C/PkgInfo"

say "checking for external libraries and personal paths"
"$BUILD_PY" -I "$RELEASE/check_bundle.py" "$APP" "$HOME" "$ROOT" || die "bundle check failed"

say "signing (identity: $IDENTITY)"
# Wheel binaries arrive signed; re-sign only what we changed or what no longer verifies, then the app.
find "$C" -type f \( -name '*.so' -o -name '*.dylib' \) -print0 | while IFS= read -r -d '' f; do
  codesign -v "$f" 2>/dev/null || codesign -f -s "$IDENTITY" --timestamp=none "$f" 2>/dev/null
done
codesign -f -s "$IDENTITY" --timestamp=none "$FW/libpython$PYXY.dylib" 2>/dev/null
codesign -f -s "$IDENTITY" --timestamp=none --identifier "$BUNDLE_ID" "$APP" 2>/dev/null
codesign --verify --deep --strict "$APP" || die "signature does not verify"

say "smoke test"
"$C/MacOS/$EXE_NAME" --version
"$C/MacOS/$EXE_NAME" --self-check >/dev/null || { "$C/MacOS/$EXE_NAME" --self-check; die "self-check failed"; }

mkdir -p "$OUT"
rm -rf "$OUT/$APP_NAME.app"
ditto "$APP" "$OUT/$APP_NAME.app"
codesign --verify --deep --strict "$OUT/$APP_NAME.app"
say "built ${OUT/#$HOME/~}/$APP_NAME.app ($(du -sh "$OUT/$APP_NAME.app" | cut -f1))"
