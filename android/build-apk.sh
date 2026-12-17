#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${ANDROID_HOME:?Set ANDROID_HOME to the Android SDK}"
: "${JAVA_HOME:?Set JAVA_HOME to a JDK 17 or later}"
export JAVA_HOME
export PATH="$JAVA_HOME/bin:$PATH"
tools="$ANDROID_HOME/build-tools/36.0.0"
platform="$ANDROID_HOME/platforms/android-36/android.jar"
out="${1:-$PWD/build/Rally-Lens.apk}"
mkdir -p "$(dirname "$out")"
temp="$(mktemp -d)"
trap 'rm -rf "$temp"' EXIT
mkdir -p "$temp/classes" "$temp/dex"
cp -R assets "$temp/assets"
printf 'window.strokeWeights=' > "$temp/assets/weights.js"
cat "${RALLY_STROKES:-../artifacts/mobile.json}" >> "$temp/assets/weights.js"
printf ';window.strokeDetails=' >> "$temp/assets/weights.js"
cat ../research/review/shots.json >> "$temp/assets/weights.js"
if [[ -n "${RALLY_MODEL:-}" ]]; then
    python3 - "$RALLY_MODEL" "$temp/assets/learned.js" <<'PYTHON'
import json,sys
from pathlib import Path
data=json.loads(Path(sys.argv[1]).read_text())
if data.get('schema')!=1 or len(data['mean'])!=20 or len(data['labels'])<2:
    raise ValueError('Unsupported personal model')
Path(sys.argv[2]).write_text('window.rallyModel='+json.dumps(data,allow_nan=False)+';')
PYTHON
fi
cp ../mobile/{index.html,core.js,app.js} "$temp/assets/"
"$tools/aapt2" compile --dir res -o "$temp/resources.zip"
manifest=AndroidManifest.xml
if [[ "${RALLY_PREVIEW:-0}" == 1 ]]; then
    manifest="$temp/AndroidManifest.xml"
    sed -e 's/package="dev.rallylens"/package="dev.rallylens.preview"/' \
        -e 's/android:name=".PracticeActivity"/android:name="dev.rallylens.PracticeActivity"/' \
        -e 's/android:label="Rally Lens"/android:label="Rally Lens Preview"/' AndroidManifest.xml > "$manifest"
fi
"$tools/aapt2" link -I "$platform" -A "$temp/assets" --manifest "$manifest" -o "$temp/resources.apk" "$temp/resources.zip"
find src -name '*.java' -print > "$temp/sources"
javac --release 17 -classpath "$platform" -d "$temp/classes" @"$temp/sources"
jar --create --file "$temp/classes.jar" -C "$temp/classes" .
"$tools/d8" --min-api 26 --lib "$platform" --output "$temp/dex" "$temp/classes.jar"
(cd "$temp/dex" && zip -q -0 "$temp/resources.apk" classes*.dex)
"$tools/zipalign" -f -p 4 "$temp/resources.apk" "$temp/aligned.apk"
key="${RALLY_LENS_DEBUG_KEYSTORE:-$PWD/build/debug.keystore}"
mkdir -p "$(dirname "$key")"
if [ ! -f "$key" ]; then
    keytool -genkeypair -keystore "$key" -storepass android -keypass android \
        -alias androiddebugkey -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Rally Lens Debug"
fi
"$tools/apksigner" sign --ks "$key" --ks-key-alias androiddebugkey --ks-pass pass:android --v4-signing-enabled false --out "$out" "$temp/aligned.apk"
"$tools/apksigner" verify --verbose "$out"
