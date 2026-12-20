# Rally Lens training room

Run trainer/start.command on macOS, or install numpy, mediapipe and opencv-python and run
`python3 trainer/server.py`. Visit http://127.0.0.1:8741/ in a browser.
Keep the process running. The server binds to loopback. The private directory is ignored by Git.

## Review and train

1. YouTube mode plays three seeded singles videos through the official iframe player.
   Use Play if autoplay is blocked. Set YOUTUBE_API_KEY in the server environment
   for YouTube Data API v3 keyword search. Find more singles and automatic pagination
   at the end consume API quota. Search, availability and embedding depend on YouTube.
2. Each segment pauses after about 1.2 seconds. Adjust the frame to the contact.
   Pick near/far or left/right player, dominant hand, view and action. Update these
   after cuts. Skip replays and ambiguous segments. Use Hit only if the type is unknown.
   Answers are deduplicated per source, player and tenth of a second. Undo removes
   the most recently written record. Save answers exports JSON.
3. The trainer never downloads YouTube media. Online answers remain pending until
   an authorized, time-aligned original is supplied in trainer/private/videos as
   VIDEO_ID.mp4. Other local MP4s work directly. Keep names and time bases stable.
   Put MediaPipe pose_landmarker_lite.task at trainer/private/pose.task. A matching
   near-player .npz from replay.py --save-tracks is optional. Rescan to match pending answers.
4. Usable poses need five visible arm samples in 400 ms. Two largest players are
   ranked per frame. Cuts or occlusion can switch players. View is metadata, not a
   learned angle correction. For each label with at least three samples, a class-balanced
   ridge classifier is refit after each answer once two classes qualify. Unknown or
   missing poses do not train it. This is experimental and separate from v9.
   Never infer generalization from these training clips. Hold out entire matches and players.

## Sandboxed automatic ingestion (owned or download-authorized files only)

The local Ollama vision model `gemma4:e2b` is installed. A sample badminton clip was
classified locally. Install the trainer runtime once with
`python3 -m venv trainer/.venv && trainer/.venv/bin/pip install numpy opencv-contrib-python mediapipe requests`.

The batch runner is `trainer/auto_pipeline.py`. Its entire download, labels, model,
and cleanup scope is `trainer/private/auto_sandbox/`; it cannot delete files outside
that folder. Add only direct-download HTTPS hostnames you are authorized to use to
`trainer/private/auto_sandbox/allowed_hosts.txt`, one hostname per line. Add URLs to
`trainer/private/auto_sandbox/inbox/sources.csv` with columns `url,filename,authorized`
and set `authorized` to `YES` only when you own the content or have download rights.
YouTube URLs are rejected; use YouTube search/player mode above for in-player review.

Run `trainer/.venv/bin/python trainer/auto_pipeline.py`. It samples the video locally,
asks Gemma for labels, and auto-trains only high-confidence predictions (default 0.93)
with detectable player and racket hand. Uncertain clips are skipped. Labels and the
experimental model are stored only in the sandbox. Once a model is saved, the runner
deletes only that downloaded copy from the sandbox. If there are not enough accepted
examples to train, it retains the copy for another pass. The sandbox has a hard 100 GiB
cap; an incoming file that would exceed it is rejected. Tune confidence and clip spacing
with `--threshold` and `--step-seconds`. These are pseudo-labels and must be checked
against held-out, human-labeled footage before use; confidence scores are not calibrated.

This runner consumes permitted direct-download URLs supplied in the manifest. It does
not autonomously discover download sources: source-specific discovery requires an
approved dataset/catalog and its permitted download method. Do not use third-party
YouTube downloaders. The YouTube API/player workflow above remains available for search
and in-player annotation without saving video files.

## Android

Use the Android build prerequisites in ../android/README.md. From the repository root,
run `python3 trainer/deploy.py` to embed the model in trainer/private/Rally-Lens-Personal.apk.
Use `python3 trainer/deploy.py --watch --install` for opt-in updates every 30 seconds
when the model changes. Use one authorized USB device, the same signing key and a
compatible dev.rallylens installation. Reinstallation interrupts active practice.
The camera activity displays the model ID and tentative suggestions for detected
swings only. The phone does not automatically fetch private files. Switch back to
the standard APK to remove the personal model. Do not publish personalized APKs.

Test with `python3 -m unittest discover -s trainer`.
