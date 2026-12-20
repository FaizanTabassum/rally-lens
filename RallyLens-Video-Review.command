#!/bin/bash
# The Mac needs both the phone's timing request and the original recording.
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
python="${RALLY_REVIEW_PYTHON:-$root/data/phase28/env/bin/python}"
head="${RALLY_REVIEW_HEAD:-$root/data/phase29/head.npz}"
if [[ ! -x "$python" || ! -r "$head" ]] || ! command -v ffmpeg >/dev/null; then
  echo "Missing the video review runtime, trained classifier or FFmpeg. See android/README.md."
  exit 1
fi
if [[ $# == 0 ]]; then
  request=$(osascript -e 'POSIX path of (choose file with prompt "Select the Rally Lens request saved on your phone" of type {"public.json"})')
  video=$(osascript -e 'POSIX path of (choose file with prompt "Select the original, unchanged match recording" of type {"public.movie"})')
elif [[ $# == 2 ]]; then
  request="$1"
  video="$2"
else
  echo "Usage: $0 request.json original.mp4"
  exit 2
fi
[[ "$request" == /* ]] || request="$PWD/$request"
[[ "$video" == /* ]] || video="$PWD/$video"
cd "$root"
"$python" -m research.video_review --head "$head" "$request" "$video"
echo "Load the saved .review.json file in the same match report on your phone."
