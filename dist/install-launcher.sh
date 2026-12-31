#!/bin/sh
# Adds "Skate It Recomp" to the application menu for the current user.
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="${XDG_DATA_HOME:-$HOME/.local/share}"
APPS="$DATA/applications"
HICOLOR="$DATA/icons/hicolor"
mkdir -p "$APPS"

# The icon name includes a short content hash: desktop shells (KDE Plasma in
# particular) cache icons by name, so a changed image under the old name keeps
# showing the old picture in the menu and taskbar until the cache is rebuilt.
SRC="$ROOT/dist/skateit-recomp.png"
[ -f "$ROOT/dist/local/skateit-recomp.png" ] && SRC="$ROOT/dist/local/skateit-recomp.png"
HASH=$(cksum "$SRC" | cut -c1-8 | tr -d ' ')
ICON="skateit-recomp-$HASH"
# Remove icons installed by earlier versions of this script.
find "$HICOLOR" -path "*/apps/skateit-recomp*.png" ! -name "$ICON.png" -delete 2>/dev/null || true
rm -f "$DATA/icons/icon-cache.kcache" "${XDG_CACHE_HOME:-$HOME/.cache}/icon-cache.kcache"
mkdir -p "$HICOLOR/512x512/apps"
cp "$SRC" "$HICOLOR/512x512/apps/$ICON.png"
for s in 256 128 64 48 32 16; do
    dst="$HICOLOR/${s}x${s}/apps/$ICON.png"
    mkdir -p "$(dirname "$dst")"
    if command -v magick >/dev/null 2>&1; then
        magick "$SRC" -resize "${s}x${s}" "$dst"
    elif python3 -c "import PIL" >/dev/null 2>&1; then
        python3 -I -c "import sys; from PIL import Image; Image.open(sys.argv[1]).resize((int(sys.argv[3]),)*2, Image.LANCZOS).save(sys.argv[2])" "$SRC" "$dst" "$s"
    else
        rm -f "$dst"  # no resizer: let the theme scale the 512px icon
    fi
done

cat > "$APPS/skateit-recomp.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=Skate It Recomp
GenericName=Native recompilation
Comment=Run the native Skate It recompilation
Exec="$ROOT/dist/launch.sh"
Path=$ROOT
Icon=$ICON
StartupWMClass=skateit-recomp
Terminal=false
Categories=Game;
StartupNotify=true
Actions=Settings;Log;

[Desktop Action Settings]
Name=Open with Settings Menu
Exec="$ROOT/dist/launch.sh" --open-menu

[Desktop Action Log]
Name=Show Last Log
Exec=xdg-open "$ROOT/skateit.log"
DESKTOP
update-desktop-database "$APPS" 2>/dev/null || true
touch "$HICOLOR" 2>/dev/null || true
gtk-update-icon-cache -q -f "$HICOLOR" 2>/dev/null || true
command -v kbuildsycoca6 >/dev/null 2>&1 && kbuildsycoca6 --noincremental >/dev/null 2>&1 || true
echo "Installed $APPS/skateit-recomp.desktop"
