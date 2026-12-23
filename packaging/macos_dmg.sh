#!/bin/bash
# Disk image for macOS, from the app that PyInstaller made: the app beside a link to Applications.
#   packaging/macos_dmg.sh dist/FlowFRET.app FlowFRET.dmg
set -euo pipefail
app=$1 image=$2
folder=$(mktemp -d)
trap 'rm -rf "$folder"' EXIT
ditto "$app" "$folder/FlowFRET.app"
ln -s /Applications "$folder/Applications"
for try in 1 2 3 4 5; do  # the system sometimes still holds the new image
  hdiutil create -volname FlowFRET -srcfolder "$folder" -fs HFS+ -format UDZO -ov "$image" && exit 0
  sleep $((try * 3))
done
exit 1
