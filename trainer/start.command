#!/bin/bash
set -e
cd "$(dirname "$0")"
if [ -x .venv/bin/python ]; then
  export PATH="$PWD/.venv/bin:$PATH"
else
  python3 -m venv .venv
  export PATH="$PWD/.venv/bin:$PATH"
  python3 -m pip install numpy mediapipe opencv-python certifi
fi
export MPLCONFIGDIR="$PWD/private/mpl"
(sleep 2; open http://127.0.0.1:8741/) &
exec python3 server.py
