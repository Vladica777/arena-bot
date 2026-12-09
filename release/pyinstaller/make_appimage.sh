#!/bin/sh
# Wrap the PyInstaller one-folder Linux build in an AppImage (used by the release workflow).
#
#   release/pyinstaller/make_appimage.sh DIST_DIR VERSION OUT_DIR
#
# DIST_DIR is dist/pyinstaller/ArenaBot. Needs curl; downloads appimagetool (continuous build).
set -eu
DIST="$1"; VERSION="$2"; OUT="$3"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
STAGE="$(mktemp -d)"
APPDIR="$STAGE/ArenaBot.AppDir"
mkdir -p "$APPDIR/usr/lib"
cp -a "$DIST" "$APPDIR/usr/lib/arena-bot"
cat > "$APPDIR/AppRun" <<'SH'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/usr/lib/arena-bot/ArenaBot" "$@"
SH
chmod +x "$APPDIR/AppRun"
cp "$ROOT/assets/icon-256.png" "$APPDIR/arena-bot.png"
cat > "$APPDIR/arena-bot.desktop" <<'DESKTOP'
[Desktop Entry]
Type=Application
Name=Arena Bot
Comment=Plays two browser mini-games by watching the screen
Exec=ArenaBot
Icon=arena-bot
Categories=Utility;
Terminal=false
DESKTOP
TOOL="$STAGE/appimagetool"
curl -fsSL -o "$TOOL" https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage
chmod +x "$TOOL"
mkdir -p "$OUT"
ARCH=x86_64 APPIMAGE_EXTRACT_AND_RUN=1 "$TOOL" --no-appstream "$APPDIR" "$OUT/Arena-Bot-$VERSION-Linux-x64.AppImage"
rm -rf "$STAGE"
