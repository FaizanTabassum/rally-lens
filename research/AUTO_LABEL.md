# Local match review

Double-click **RallyLens-Auto-Label.command**, choose a landscape recording, and pick the player mode. Long games may take longer to analyze than their playing time. For a short test, use the terminal in the RallyLens folder.

```bash
# Review two minutes beginning at 3 minutes 30 seconds with an annotated preview.
RALLY_PREVIEW=1 ./RallyLens-Auto-Label.command "match.mp4" navy 210 120
# Review a one-minute interval of a singles recording.
./RallyLens-Auto-Label.command "singles.mp4" near 300 60
```

- **Near player** follows a nearby hitter. In doubles the identity can change between contacts.
- **Navy shirt** looks for a dark blue shirt and adds yellow shuttle detection. Set `RALLY_HAND=left` or `RALLY_HAND=right` to flag matches to the opposite hand. This selects a wrist for checking racket matches. Forehand and backhand still require review.
- **Near player with yellow shuttle** adds color tracking when no shirt filter is needed.

Results go under `data/auto/reviews`. An identical run reuses a completed scan. A partial scan restarts. Leave the original recordings in place. The optional local preview is silent and uses the analysis rate. The default player uses the original movie, which may require Chrome for some codecs.

## Review workflow

In `review.html`, select **View contact**, confirm the hitter during slow replay, then select a stroke or use the suggestion. Choose **No hit** when someone else struck the shuttle. Leave unresolved events blank. Only explicit choices enter **Export reviewed labels**. Export before closing the browser. Unmarked contacts missed by the detector need separate review of the continuous recording.

The review shows source times in seconds. The tracker processes up to 30 samples per second at a reference height of 360 pixels. Blue and yellow lines show the approach and exit. The white circle marks a proposed contact, green marks the player and magenta outlines a nearby racket. The detector checks nearby frames to compensate for blur. It shows the timing offset for each match. Two players can overlap in a camera view.

- `shuttle.csv` records observed, interpolated and missing samples for the main trajectory. Interpolation aids visualization only. Color detections can supply additional contacts during gaps.
- `turns.json` includes candidate turns and launches before the player check.
- `events.json` records contacts with pose evidence, candidate flight, racket geometry and review flags. Projected speeds are in pixels per second.
- `auto-labels.json` contains machine suggestions, pose alternatives and warnings. All start unreviewed. A blank shot means insufficient evidence to assign a shot to this player. A draft requires agreement across pose, flight and racket checks. Pose scores are model outputs and do not measure system accuracy.

The model can suggest short and long serves, smashes, drops, clears, drives, lifts, net shots, cross-net shots, net kills, blocks and pushes. Fine variations such as slice direction, flick serves and deception need visual confirmation. This workflow leaves mobile weights unchanged.

## Local setup

Use FFmpeg and FFprobe on your PATH. The macOS launcher expects `trainer/.venv/bin/python` with NumPy, OpenCV, MediaPipe and ONNX Runtime, plus a Pose Landmarker task at `trainer/private/pose.task`. Set `RALLY_TRAINER` or `RALLY_FFMPEG` to override the trainer folder or FFmpeg binary.

Keep the three ONNX models under `data/vision/`. The linked weights are separate downloads. Check the model authors' terms before use or redistribution.

1. Save [TrackNetV3 FP32](https://huggingface.co/jinergenkai/badminton-analysis-web/blob/main/tracknet3_fp32.onnx) as `tracknet.onnx`.
2. Save the detector and pose tensors from the [RacketVision checkpoints](https://huggingface.co/linfeng302/RacketVision-Models/tree/a3760773233a0988c9605259743fbdd87c59d3a3/checkpoints) as `detector.pth` and `pose-weights.pth`. Use the SHA-256 values below to identify the inputs.
3. From the repository root, run the following commands with Python 3.11 or later, PyTorch, NumPy, ONNX and ONNX Runtime installed. Conversion checks the input hashes, writes `racket-det.onnx` and `racket-pose.onnx` and checks the exported outputs against PyTorch.

```bash
python -m research.convert_rackets det
python -m research.convert_rackets pose
```

### Input file checksums

    c0a4248e4626cb14c90375d8304d710caff0ef039590db9e3f515908fb19c513  tracknet.onnx
    e6ad74371259d844b11529a64b09052edaec4277ce9ebeeca64d77b9131a19cd  detector.pth
    faab22d4c8753759a6c6d4b48241e97b560f5a1b4374ba5cd4074932801a51e2  pose-weights.pth

## Reviewing serves

In the review filter, choose **All serve suggestions**. An unverified shot does not enter the reviewed export until you select it. Your edits are scoped to each recording's review page. Export the reviewed labels on that page before leaving.

The yellow-shuttle modes check for a compact downward release that accelerates before a rising shot. A short missing section needs observations consistent with the outgoing path. When the body is moving, the detector can use an earlier free wrist and a matched racket as support. It can try a tighter crop on the contact frame to resolve the server in doubles. Recovered players and broken flights require review. Other recordings use the main shuttle path and pose checks.

Check the rally context. Passing the shuttle back, a practice feed and a serve can look very similar. A serve suggestion describes a visible action. It cannot establish legality or a particular service variation without further evidence.

## Desktop stroke model

The desktop launcher and Python auto-label command look for `data/strokes/current.json`, then `data/temporal-mobile/candidate/mobile.json`, then the bundled `artifacts/mobile.json`. Arm motion features require the trained desktop model. Set RALLY_MODEL to an absolute JSON path for a launcher override. This affects desktop auto-labeling only.

The desktop ensemble combines hip-centered poses with arm extension and motion across twelve time steps. A fast downward exit with a raised wrist supports a smash. A slower descent with overhead pose support suggests a drop. A drive needs a fast, nearly level exit and support from the pose model. A net shot needs a softer exit with limited vertical travel. The rules use apparent speed relative to the hitter's torso, so camera angle matters. Look for the evidence beside the racket details and in `stroke_evidence` in the machine export.

When a yellow shuttle disappears just after contact, a weak detection can be checked against the approach, an intermediate color observation and two strong observations on the rising flight. A lift recovered this way requires a racket match and always needs review. A long serve needs visible rise above the shoulders. A serve with uncertain depth stays untyped. After a change of ends, the distant player may be too small for reliable assignment.

### Retraining

Use the project root and the research environment with PyTorch and scikit-learn. Prepare the ShuttleSet joint clips and labels using `./fetch-data.sh`. If the split archives for this extraction are missing, generate them before training.

```bash
python - <<'PYTHON'
from pathlib import Path
import numpy as np
from train import read_data
root = Path('data')
splits, skipped = read_data(root)
for name, (x, y, hand, g) in splits.items():
    path = root / (name + '.npz')
    if not path.exists():
        np.savez_compressed(path, x=x, y=y, g=g)
PYTHON
python -m research.stroke_fit --prepare --fit --evaluate
```

Preparation cross-checks clip keys and families against ShuttleSet match annotations. The fit uses only training matches, excluding the evaluation players. Selection uses the validation split. The final evaluation uses matches 39, 40 and 42. Use `--baseline PATH` to choose the reference classifier. The default uses the local temporal candidate if available or the bundled mobile model otherwise. The fit excludes personal recordings, automatic suggestions and review exports. Only the combined `data/strokes/candidate/strokes.json` is a desktop deployment file. Compare `data/strokes/candidate/metrics.json` before updating `data/strokes/current.json`. Retraining leaves the installed weights in place.
