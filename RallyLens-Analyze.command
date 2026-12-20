#!/bin/bash
# Analyze a fixed-camera yellow shuttle recording. Keep clips and labels on this Mac.
set -euo pipefail
cd "$(dirname "$0")"
runtime="${RALLY_TRAINER:-$PWD/trainer}"
python="$runtime/.venv/bin/python"
pose="$runtime/private/pose.task"
model="${RALLY_STROKES:-artifacts/mobile.json}"
if [[ ! -x "$python" || ! -r "$pose" || ! -r "$model" ]]; then
  echo "Missing local pose runtime or model. See research/FLIGHT.md."
  exit 1
fi
if [[ $# -gt 0 ]]; then
  video="$1"
  player="${2:-near}"
else
  video=$(osascript -e 'POSIX path of (choose file with prompt "Select a fixed-camera match with a yellow shuttle" of type {"public.movie"})')
  player=$(osascript -e 'button returned of (display dialog "Which player should Rally Lens follow?" buttons {"Cancel", "Near player", "Navy shirt"} default button "Navy shirt")')
fi
opts=()
if [[ "$player" == "Navy shirt" || "$player" == "navy" ]]; then
  opts=(--navy)
  player=navy
else
  player=near
fi
export MPLCONFIGDIR="$PWD/data/.mpl" XDG_CACHE_HOME="$PWD/data/.cache" VECLIB_MAXIMUM_THREADS=1
key=$("$python" -c 'import hashlib,sys,pathlib
p=pathlib.Path(sys.argv[1]).resolve(strict=True)
print(hashlib.sha256(f"{p}:{p.stat().st_mtime_ns}:{p.stat().st_size}".encode()).hexdigest()[:16])' "$video")
dir="data/flight/$key"
mkdir -p "$dir"
if [[ ! -f "$dir/points.npz" ]]; then
  "$python" -m research.flight_scan "$video" "$dir/points.npz" --ffmpeg "${RALLY_FFMPEG:-ffmpeg}"
fi
"$python" -m research.flight_review "$video" "$dir/points.npz" "$pose" "$model" "$dir/$player" --workers 2 ${opts[@]+"${opts[@]}"}
echo "Saved $PWD/$dir/$player/review.html"
if [[ "${RALLY_NO_OPEN:-0}" != 1 ]]; then open "$dir/$player/review.html"; fi
