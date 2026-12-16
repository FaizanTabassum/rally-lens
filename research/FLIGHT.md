# Rally Lens preview

## Review a local yellow-shuttle recording

On macOS, double-click `RallyLens-Analyze.command`, select the movie and choose **Navy shirt** or **Near player**. Use a stationary rear camera, good light and a 15–120 fps recording. The navy option works best with one player in a dark blue shirt. The other option follows a large near-side pose and may switch partners in doubles.

The launcher expects FFmpeg and FFprobe on the path, a Python environment in `trainer/.venv/` with MediaPipe, NumPy and OpenCV, and a Pose Landmarker task at `trainer/private/pose.task`. Set `RALLY_FFMPEG` or `RALLY_TRAINER` for other locations. The launcher reads `artifacts/mobile.json` by default. Set `RALLY_STROKES` to test a different local model. Run from Terminal with a movie path and `navy` or `near` to bypass the picker. No server or network service is required on the Mac.

The first pass scans every frame and caches compact yellow spots. The second links arcs, pairs possible direction or speed changes, and checks for a nearby visible wrist and enough poses for two shifted predictions. The preview ring estimates contact at the end of the incoming arc. The page uses the original local movie, which needs to stay in place. Frame buttons step at the nominal rate, so exact decoding may vary with the browser or a variable frame rate.

Choose **View contact** and **Replay ¼×**. Blue dots show incoming flight and yellow dots show outgoing flight. The pose score belongs to the classifier only. Flight hints use projected motion, which cannot measure true speed or distinguish all overheads. The detector will miss contacts when either arc is missing, including short serves and occluded net play. It can also mistake another player's shot or colored background motion for the shuttle.

Use **Export reviewed labels** before closing. To reload, place that file beside the generated review.html as visual-review.json and rerun the launcher. Keep the reviewed file separate from events.json, which contains automatic proposals. No proposed label is automatically used to train the model.

## Android preview

The separate debug APK uses package `dev.rallylens.preview`. Use the build command below to include a locally trained temporal pose model. The phone uses the existing MediaPipe web runtime, which may download scripts and pose weights over HTTPS. Flight tracking currently runs on the Mac. Android replays step through captured frames, sampled less frequently than the camera stream.

For first use choose **All swings**, select the racket hand and tap the player's torso. Recheck identity after occlusion. A correction may include a variation. Flick serves and drive serves are manual categories. Training skips categories outside the 12 model labels. Pull preview corrections with `python -m mobile_reviews --pull --preview` on an authorized connected phone.

With the SDK and JDK from LOCAL_SETUP.md, rebuild locally from the project root.

```sh
RALLY_PREVIEW=1 RALLY_STROKES="$PWD/data/temporal-mobile/candidate/mobile.json" \
  ./android/build-apk.sh "$PWD/android/build/RallyLens-Preview.apk"
```

## Reproduce the model comparison

Install the research Python dependencies and Node.js. The three cached split files in `data/` must contain x, y and g from the same ShuttleSet extraction. Choose the model and its temperature on validation data before scoring the held-out players.

```sh
d=data/temporal-mobile
python -m research.temporal_mobile --out "$d/a" --seed 41 --jitter .45
python -m research.temporal_mobile --out "$d/b" --seed 79 --jitter 0
python -m research.temporal_mobile --out "$d/c" --seed 99 --jitter .85
python -m research.compare_mobile --out "$d/candidate" "$d/a" "$d/b" "$d/c"
python -m research.verify_mobile "$d/candidate/mobile.json"
```

The comparison saves per-class F1 and confusion matrices in `candidate/mobile_metrics.json`. These scores assume a known player and stroke window. Evaluate player tracking and contact timing on separate matches.

## Add training examples

Use `--extra data/extra.npz` on every training and comparison command for reviewed shots with arrays `x`, `y` and `g`. Use negative group IDs and the existing classifier labels.

For unlabelled motion, add `--motion data/practice.npz` to the training commands. Each file contains a finite array `x` with shape `(N, 12, 24)`. For three timing offsets with shape `(N, 3, 12, 24)`, training takes the centre window. Each row represents 12 frames of 24 joint coordinates in the same order as the supervised inputs. Keep evaluation matches separate.

The network learns to reconstruct three hidden frames alongside supervised stroke classification. The reconstruction layer stays out of the phone model. Titles, file names and automatic suggestions never set shot labels. Compare the result against the previous model before changing the app default.

## Run checks

```sh
python -m unittest research.test_temporal_mobile research.test_flight research.test_tutorial_fit test_mobile_model test_events
node android/test-live.js
node android/test-replay.js
```
