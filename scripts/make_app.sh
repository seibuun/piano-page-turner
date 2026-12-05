#!/bin/bash
# Make "Page Turner.app" on your Desktop: click it to turn the voice turner on or off.
set -euo pipefail
DIR="$(cd "$(dirname "$0")/.." && pwd)"
APP="$HOME/Desktop/Page Turner.app"
[ -e "$APP" ] && { echo "$APP already exists; remove it first to rebuild."; exit 1; }
osacompile -o "$APP" \
  -e "set out to do shell script quoted form of \"$DIR/scripts/toggle.sh\"" \
  -e 'display notification out with title "Page Turner"'
R="$APP/Contents/Resources"
cp "$DIR/assets/PageTurner.icns" "$R/applet.icns"
rm -f "$R/Assets.car"
plutil -remove CFBundleIconName "$APP/Contents/Info.plist" 2>/dev/null || true
plutil -replace CFBundleIdentifier -string "local.pageturner" "$APP/Contents/Info.plist"
plutil -replace NSMicrophoneUsageDescription -string "Page Turner listens for you to say “turn” or “back”." "$APP/Contents/Info.plist"
xattr -cr "$APP"
codesign --force --deep -s - "$APP"
touch "$APP"
echo "Made $APP"
