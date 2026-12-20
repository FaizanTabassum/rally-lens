#!/bin/bash
# Local match review. Usage: RallyLens-Auto-Label.command movie.mp4 [near|navy|yellow] [start] [duration]
set -euo pipefail
base="$(cd "$(dirname "$0")" && pwd)"
runtime="${RALLY_TRAINER:-$base/trainer}"
python="$runtime/.venv/bin/python"
pose="$runtime/private/pose.task"
model="$base/data/strokes/current.json"
if [[ ! -f "$model" ]]; then model="$base/data/temporal-mobile/candidate/mobile.json"; fi
if [[ ! -f "$model" ]]; then model="$base/artifacts/mobile.json"; fi
model="${RALLY_MODEL:-$model}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
ffmpeg="${RALLY_FFMPEG:-$(command -v ffmpeg || true)}"
[[ -n "$ffmpeg" ]] || { echo "Install FFmpeg or set RALLY_FFMPEG."; exit 1; }
for f in "$python" "$pose" "$model" "$ffmpeg" "$base"/data/vision/{tracknet,racket-det,racket-pose}.onnx; do
  [[ -r "$f" ]] || { echo "Missing $f. See research/AUTO_LABEL.md"; exit 1; }
done
if [[ $# -gt 0 ]]; then
  video="$1"
  player="${2:-near}"
else
  video=$(osascript -e 'POSIX path of (choose file with prompt "Choose a fixed-camera badminton match" of type {"public.movie"})')
  player=$(osascript -e 'set picked to choose from list {"Near player", "Navy shirt", "Near player with yellow shuttle"} with prompt "Choose a player. In doubles, near player can switch between partners." default items {"Near player"}' -e 'if picked is false then error number -128' -e 'item 1 of picked')
fi
args=()
case "$player" in
  "Navy shirt"|navy) player=navy; args+=(--navy);;
  "Near player with yellow shuttle"|yellow) player=yellow; args+=(--yellow);;
  "Near player"|near) player=near;;
  *) echo 'Choose near, navy or yellow.'; exit 1;;
esac
video=$("$python" -c 'import sys,pathlib;print(pathlib.Path(sys.argv[1]).resolve(strict=True))' "$video")
cd "$base"
export MPLCONFIGDIR="$PWD/data/.mpl" XDG_CACHE_HOME="$PWD/data/.cache" VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/data/vision/runtime"
start="${3:-0}"
hand="${RALLY_HAND:-}"
if [[ -n "$hand" ]]; then args+=(--hand "$hand"); fi
if [[ "${RALLY_PREVIEW:-0}" == 1 ]]; then args+=(--preview); fi
if [[ -n "${4:-}" ]]; then args+=(--seconds "$4"); fi
key=$("$python" -c 'import hashlib,sys,pathlib
p=pathlib.Path(sys.argv[1])
print(hashlib.sha256(str((sys.argv[1:],p.stat().st_mtime_ns,p.stat().st_size)).encode()).hexdigest()[:16])' "$video" "$player" "$start" "${4:-}" "$hand")
out="data/auto/reviews/$key"
echo "Reviewing $video locally. Results will be saved to $PWD/$out"
"$python" -u -m research.auto_label "$video" "$out" --start "$start" --task "$pose" --model "$model" --ffmpeg "$ffmpeg" ${args[@]+"${args[@]}"}
echo "Saved $PWD/$out/review.html"
if [[ "${RALLY_NO_OPEN:-0}" != 1 ]]; then open "$out/review.html"; fi
