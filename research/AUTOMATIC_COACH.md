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


## Phase 13 doubles review

This optional local step uses two fixed cameras and specific lineups. It requires FFmpeg, OpenCV, NumPy, SciPy, Pillow and the MediaPipe pose task. Use your local Phase 12 benchmark output under `data/phase12-coach/{withheld,held}` for the personal profile. The match profile needs the Phase 5 source fingerprint and Phase 7 doubles events. Both need the original recording and their existing tracking caches.

```sh
python -m research.doubles_scan "$MOVIE" --profile personal --task "$POSE_TASK"
python -m research.doubles_tactics --profile personal
python -m research.doubles_scan "$MATCH_MOVIE" --profile match --task "$POSE_TASK"
python -m research.doubles_tactics --profile match
python -m research.doubles_view
python -m unittest research.test_doubles_tactics
```

Each scan collects pose and footwear observations at 6 Hz. The first run caches private frames and arrays under `data/phase13/scans`. Re-run the scan before analysis when sources or task weights change. The JSON and shot and rally CSV files use original video times. The maps require both profiles. An optional custom replay uses `python -m research.doubles_replay "$MOVIE"` and local `data/phase13/replay-cases.json`. Each entry in the JSON array contains an excerpt ID, source time in seconds, title, cue, three lines of text separated by newline characters, and the left edge of a 420 px crop in the 960 px reference image.

- In the personal view, the far side contains the red-shoe player and their current partner. Near player IDs reset at each excerpt. In the match view, the system groups runs of three or more automatic calls separated by at most 2.5 seconds. Point boundaries can differ from these groups. Pose, shirt and footwear rules and the court projection need recalibration for other videos.
- Each floor position requires a second observation within 1.6 m in an adjacent sample. A missing track stays missing. Each map includes only paired samples on that team and scales colour to its own peak. The near court is reflected in depth for comparison. Left and right refer to the camera image.
- Pair spacing below 1.35 m counts as close. A dominant axis needs 1.35 m of separation and more than 1.3 times the other axis. Other formations are staggered. A change needs three consecutive observations in each stable shape with no missing sample and at most three intermediate samples. At contact, shape and lateral gap require independent adjacent agreement. A 2.7 m gap between player centres or toward a sideline only suggests a lane to review. It does not account for racket reach.
- Only the personal profile evaluates simultaneous reaches. Both right wrists must extend from opposite directions toward the same measured shuttle position. No point outcomes are assigned. Contact and shot estimates come from earlier models. Coverage and call accuracy measure different things.
- To repeat the optional checks, use `python -m research.doubles_check`. Supply a private `data/phase13/checks.json` keyed by excerpt ID, each value containing a zero-based sample index followed by four foot-centre coordinate pairs in far 1, far 2, near 1, near 2 order at 960 × 540. The two personal near players are matched one-to-one without identity. The contact comparison uses the existing Phase 5 marks and one-to-one time and side matching within 150 ms.

## Phase 14 tracking and rally endings

This desktop experiment follows the same two fixed views as the doubles review. It runs offline. It uses local tracking observations, calibration, split manifests and training annotations. A checkout alone supports the synthetic tests. The match-specific inputs and outputs stay private.

Run the Phase 13 steps first. To refit, keep the original match digest as a single hexadecimal SHA-256 value in `data/phase5/source.sha256`. Use the verified stroke examples, tutorial and supplemental pose windows, development match marks, and split manifests that correspond to the two cached recordings. Refit requires the same right-handed personal player and camera calibration. Match footage before 420 seconds supplies the training examples. The separate test interval starts at 420 seconds.

```sh
python -m research.rally_finish "$MOVIE" "$MATCH_MOVIE" --refit "$POSE_TASK"
python -m research.finish_replay "$MOVIE"
python -m unittest research.test_doubles_tactics research.test_rally_finish
```

Omit `--refit "$POSE_TASK"` to reuse the completed Phase 14 fits. The command checks each source and verifies that the refitted times, sides and shot types agree with the cached observation windows. If contacts change, regenerate the doubles observations using the new benchmark outputs before comparing results. The report requires the Phase 13 player samples for those exact intervals. No model weights are installed on the phone.

### Reading the results

Under `data/phase14/`, each profile has an endings CSV, shot CSV, rally CSV, court map and JSON evidence. The personal replay selects an overlap and contrasting endings when available. Source clocks refer to the original recording. The optional 30 Hz JPEG caches under `frames/` can be removed after processing. The replay reads the original movie.

- **Player identity**. A repeated red-shoe observation helps distinguish overlapping shirts. For a gap of up to four 6 Hz samples, local image features must agree when tracked from both ends. Estimated positions never become new optical flow anchors. The JSON distinguishes direct positions, red-shoe measurements, reassigned partner poses and two-way flow. The maps include accepted estimates. The fraction of samples with a pair is coverage.
- **Landings**. The detector looks for descent, a nearby yellow object, rebound and later stationary observations. The estimated impact precedes the final resting position. It projects the impact to the calibrated floor and repeats the projection with four-pixel offsets. Ambiguous boundaries, proximity to the net, missing observations and cuts can prevent an outcome. A rebound without settlement remains unconfirmed.
- **Likely outcomes**. An apparent in-court landing suggests the opposite team won the exchange. An outside landing also needs a continuous, direct outgoing flight from the other side. Standalone serves, long gaps after the last known shot and uncertain final flights stay open for review. The detector cannot establish faults, lets or the official score. Do not sum these selected excerpts into a match score.
- **Evaluation**. `scores.json` measures the refitted personal contacts and families. `doubles.json` measures tournament contact timing, side and shot hints. `evaluation.json` compares tracking coverage, with sparse foot-centre checks when supplied. Reusing the same recordings measures regressions. Evaluate outcome accuracy against separately marked complete rallies in a new session.
