# Rally Lens local machine handoff

Last checked: 2026-12-15. This file records installations on Faizan's Mac so
future sessions can reuse them instead of reinstalling SDKs or model weights.
The paths below are specific to this computer; check whether each path exists
before installing anything.

## Repository and Git

- Current working checkout: `/Users/faizan/Documents/Codex/2026-11-28/new-chat/rally-lens`
- Active branch at handoff: `feature/training-loop`
- Remote: `https://github.com/FaizanTabassum/rally-lens.git`
- Continue from GitHub by fetching branches; do not replace this checkout or
  overwrite its ignored private data.

## Android build tools (already installed through Unity)

- Android SDK: `/Applications/Unity/Hub/Editor/6000.6.4f1/PlaybackEngines/AndroidPlayer/SDK`
- Android platform 36: `.../SDK/platforms/android-36`
- Build tools 36.0.0: `.../SDK/build-tools/36.0.0`
- JDK: `/Applications/Unity/Hub/Editor/6000.6.4f1/PlaybackEngines/AndroidPlayer/OpenJDK`
- Build from repository root without installing another SDK/JDK:

      ANDROID_HOME=/Applications/Unity/Hub/Editor/6000.6.4f1/PlaybackEngines/AndroidPlayer/SDK \
      JAVA_HOME=/Applications/Unity/Hub/Editor/6000.6.4f1/PlaybackEngines/AndroidPlayer/OpenJDK \
      ./android/build-apk.sh

The debug keystore lives under ignored `android/build/`; keep it and the
personalized APK private. Reusing the same keystore is required for in-place
Android updates.

## Ollama and vision models (already installed)

- Ollama executable: `/opt/homebrew/bin/ollama`
- Model store: `/Users/faizan/.ollama/models` (about 27 GB at last check)
- Installed: `gemma4:latest` (vision), `gemma4:e2b` (vision, used by the local
  labeler), `qwen3.5:9b` (vision), and `hermes3:8b`.
- Check before pulling anything: `ollama list` and `ollama show gemma4:e2b`.
- If the daemon is stopped: `ollama serve`. Do not run `ollama pull` for models
  already listed.
- A local sample badminton clip was successfully analyzed by `gemma4:e2b`.

## Python environments and private data

- Trainer virtual environment: `trainer/.venv/` in this checkout. It already
  has Python 3.14-compatible `numpy`, `opencv-contrib-python`, `mediapipe`, and
  `requests` installed. Verify with
  `trainer/.venv/bin/python -c 'import cv2, mediapipe, numpy, requests'`.
- Trainer local files: `trainer/private/` (ignored by Git), including review
  database, pose task, personal model, and existing local sample clips.
- Automated pipeline sandbox: `trainer/private/auto_sandbox/` (ignored by Git).
  Its inbox and allowed-host list are initialized. Never commit or replace this
  folder when syncing branches.
- Main pose dataset, if present, is under `data/` and is ignored by Git.
- Do not rerun `fetch-data.sh` if its verified archives and extracted dataset
  are already present.

## Current video-data status

- Existing ShuttleSet pose data/model is separate from RGB video and is already
  sufficient for the current pose-classifier baseline.
- The local ingestion runner is `trainer/auto_pipeline.py`; it accepts only
  authorized direct HTTPS downloads from explicitly allowlisted hosts. It keeps
  its model, labels, and downloads inside `trainer/private/auto_sandbox/` and
  only deletes copies it put there after saving a trainable model.
- YouTube search/player review remains in the training room. Do not add a
  third-party YouTube downloader.
- Candidate datasets were investigated on 2026-12-15. Mendeley's 884-video
  archive is marked CC BY 4.0, but describes a mixture including YouTube
  broadcasts whose original rights are unclear; it was not downloaded.
  BadmintonSkill-23 has participant RGB video, but requires dataset approval
  and a signed data-use agreement for RGB archives (~132 GB total). No new
  external video corpus has been downloaded.

## Continue work

1. Read `trainer/README.md` and this file before setting up tools.
2. Check installed SDK/model/runtime paths above before downloading anything.
3. Keep all private video work inside `trainer/private/auto_sandbox/`.
4. Run trainer checks with `trainer/.venv/bin/python -m unittest discover -s trainer`.

## Frozen video experiment

The verified V-JEPA 2 ViT-L checkpoint is under ignored data/vjepa2 in this
checkout. Use --local data/vjepa2 to avoid downloading the weights again.
The pilot environment was /tmp/rl-probe-env. If it has expired, follow
[the research setup](research/README.md). Keep pilot.npz and raw recordings private.
