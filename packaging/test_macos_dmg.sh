#!/bin/bash
# Copies the app out of the disk image, as a user would, starts it and takes a picture of the screen.
#   packaging/test_macos_dmg.sh FlowFRET.dmg project.ffproj screen.png
set -euo pipefail
image=$1 project=$(cd "$(dirname "$2")" && pwd)/$(basename "$2") screen=$3
place=$(mktemp -d)
mkdir "$place/disk"
hdiutil verify -quiet "$image"
hdiutil attach -nobrowse -readonly -mountpoint "$place/disk" "$image"
test "$(readlink "$place/disk/Applications")" = /Applications
ditto "$place/disk/FlowFRET.app" "$place/FlowFRET.app"
hdiutil detach "$place/disk" || hdiutil detach -force "$place/disk"
codesign --verify --deep --strict "$place/FlowFRET.app"
test -n "$(find "$place/FlowFRET.app" -name LICENSE -path '*Resources/LICENSE')"
open -a "$place/FlowFRET.app" "$project"
sleep 25
pgrep -f "$place/FlowFRET.app/Contents/MacOS/FlowFRET"
screencapture -x "$screen" || echo "no picture of the screen"
pkill -f "$place/FlowFRET.app/Contents/MacOS/FlowFRET"
