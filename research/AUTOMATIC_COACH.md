# Automatic session coaching

The desktop experiment builds a coaching report from the calibrated far-court detector. It reuses the existing shuttle and player observations and reads the original video again for a short pose window around each candidate. Contact and shot labels from visual review stay separate from inference. The phone and watch models are unchanged.

## Run a session

Use the research Python environment with NumPy, SciPy, scikit-learn, OpenCV, MediaPipe, joblib, ONNX Runtime and FFmpeg. Supply a local MediaPipe pose landmarker task and use the recorded player's racket hand.

```sh
python -m research.automatic_coach "$MOVIE" --task "$POSE_TASK" --hand right \
  --closing --clips opening second closing --output data/coach-live
```

This command expects a prepared private profile. A fresh clone can run the synthetic tests. It cannot reproduce a private session without the corresponding observations and trained parameters.

- The default root is `data/`. Use `--root` to change it.
- The profile needs `phase3/court.json`, `strokes/current.json`, the expert classifier, blend and context files in `phase4/fit/`, and `phase7/fit/personal.json` including shared flight and arm parameters.
- Each clip has a scan directory with its summary, TrackNet scan, shuttle CSV, turns and events, plus matching red-shoe, player-pose and crop arrays. The closing profile uses `phase6/{raw,red,poses,crops}/`. Omit `--closing` for the development layout resolved by `research.red_evaluate.sources`. Keep one video clock and non-overlapping intervals.
- The profile assumes a fixed 16:9 court, a calibrated far side, one navy-shirted player with red shoes, a 640 × 360 shuttle map and a 960 × 540 footwear map. A different recording needs a matching profile and calibration. Clip names are identifiers from the prepared observations.

Open **Session.md** for drills, rally sequences and the review queue. **automatic.csv** contains per-contact evidence. **session.json** includes all likely rally intervals, even when the selected player has no accepted contacts. Keep these files and the pose cache private.

## Reading the results

The confidence filter requires a likely flight segment, player evidence and agreement with a trajectory cue. A low contact score can qualify only with visible wrist support and a measured incoming and outgoing flight. Scores rank detector proposals. They are not calibrated probabilities. Coaching eligibility never verifies a training label. A sequence lists only the selected player's contacts. Follow-up times stop at a new serve, another rally or an intervening review call.

The possible-finish flag requires a descending path, an apparent landing on the opposite half, subsequent stationary observations and no detected intervening turn. Treat it as a replay suggestion. A camera cut or missing shuttle can hide a return. The system does not award points.

Each pose metric has separate visibility checks. The elbow angle and knee bend use estimated 3D joints near contact. Knee bend is zero for a straight leg. Shoulder turn is the absolute change in estimated shoulder yaw between preparation and follow-through. Contact height is the shuttle's vertical offset above the shoulder midpoint divided by torso length in the image. Hip offset is the horizontal distance from the ankle midpoint in half-stance units. This is a positioning cue, not a measure of physical stability.

Foot spread and torso travel use screen coordinates normalised by estimated torso size. Narrowing time marks a sustained 30% decrease in visible shoe separation after a wide reach. Half-return time measures a sustained halfway crossing toward the earlier horizontal torso position. Neither establishes tactical readiness. Cropping, an oblique view, overlaps and jumps can distort estimates. Empty fields mean unavailable evidence.

## Reproducibility

```sh
python -m unittest research.test_session_coach research.test_automatic_coach
python -m research.coach_benchmark "$MOVIE" --task "$POSE_TASK" --hand right \
  --output data/coach-evaluation
```

The benchmark additionally needs the Phase 6 development, block and test manifests and their checksums, the Phase 3 interval references and the shared model. Pass a refitted shared model with `--shared`. Personal contact and family models are refitted with each contiguous block withheld. A separate fit on all development intervals produces the final held-clip predictions.

Check **scores.json** for raw and coaching-filtered scores. Match each mark once within 150 ms, retaining the pre-existing uncertainty exclusions. Correct per call measures the reliability of issued predictions. Correct per mark includes misses and abstentions. Rally overlap uses one-to-one temporal intersection over union of at least 0.5. A previously used match supports regression checks only. Validate on a new session before making general accuracy claims.

