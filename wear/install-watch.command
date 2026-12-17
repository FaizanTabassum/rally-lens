#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
adb="${ANDROID_HOME:-/Applications/Unity/Hub/Editor/6000.6.4f1/PlaybackEngines/AndroidPlayer/SDK}/platform-tools/adb"
if [[ ! -x "$adb" ]]; then adb="$(command -v adb)"; fi
apk="watch/build/outputs/apk/debug/watch-debug.apk"
if [[ ! -f "$apk" ]]; then apk="Rally-Lens-Watch-0.10.0.apk"; fi
[[ -f "$apk" ]] || { echo "Place Rally-Lens-Watch-0.10.0.apk next to this script.";exit 1; }
echo "Connect the watch and Mac to the same Wi-Fi. On the watch, open Developer options > Wireless debugging."
read -rp "Enter the IP:port from Pair new device (or press Return if already paired): " pair
if [[ -n "$pair" ]]; then "$adb" pair "$pair"; fi
read -rp "Enter the watch IP:port on the main Wireless debugging screen: " address
[[ -n "$address" ]] || exit 1
"$adb" connect "$address"
"$adb" -s "$address" shell pm list features | grep -F 'feature:android.hardware.type.watch' >/dev/null || { echo "No Wear OS watch detected. Check the connection port.";exit 1; }
"$adb" -s "$address" install -r "$apk"
"$adb" -s "$address" shell am start -n dev.rallylens/.WatchActivity
"$adb" disconnect "$address"
echo "Rally Lens installed. Turn off wireless debugging."
