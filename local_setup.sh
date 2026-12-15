#!/bin/sh
set -eu
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python3}
if [ ! -d .venv ]; then
    "$PYTHON" -m venv .venv
fi
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt opencv-python requests

if ! curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
    if command -v ollama >/dev/null 2>&1; then
        (ollama serve >/dev/null 2>&1 &)
        n=0
        until curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; do
            n=$((n+1)); [ "$n" -lt 30 ] || { echo "Ollama did not start" >&2; exit 1; }
            sleep 1
        done
    else
        echo "Install Ollama from https://ollama.com/download, then rerun this script." >&2
        exit 1
    fi
fi
model=${VISION_MODEL:-qwen2.5vl:3b}
if ! ollama list | awk 'NR>1 {print $1}' | grep -Fxq "$model"; then
    ollama pull "$model"
fi
./fetch-data.sh
.venv/bin/python train.py --data data --out artifacts
echo "Setup complete. See README.md for local labeling and retraining."
