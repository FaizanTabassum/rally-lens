# Rally Lens · Badminton coach and match tracker

[Product roadmap and milestones](ROADMAP.md)

The next milestone is synchronized Android camera and Wear OS motion capture. Live earphone coaching, session review and community features are planned. The current implementation runs offline on a laptop.

## Laptop stroke models

Two supervised classifiers trained on professional singles stroke clips on a Mac. One predicts 12 stroke families. The other predicts the dataset's backhand flag. The weights, scaler, classes, and layer biases are stored in plain NumPy archives.

### One-command local setup and labeling

Run `./local_setup.sh` on macOS or Linux to create a Python environment, install the project dependencies, start Ollama if needed, download the local `qwen2.5vl:3b` vision model, fetch the public pose dataset and labels, and train the existing stroke and backhand models. The model download is several GB and requires a working internet connection. Ollama processes video frames on this computer; clips and labels are not uploaded by this workflow.

The fetched ShuttleSet archive contains pose sequences and annotations, not source videos. The vision model therefore cannot relabel that archive. To create local suggestions for your own contact-centered video clips, run:

    .venv/bin/python local_label.py clips/*.mp4

The script samples frames locally and asks Ollama for a suggested stroke and hand label. It asks you to accept, edit, or reject each suggestion. Only labels marked reviewed can be used by `train_local.py`. That trainer expects one matching pose sequence in `data/local_poses/<video-name>_joints.npy` per reviewed video, keeps video groups separate for evaluation, and writes `artifacts/local_stroke.npz`. It needs at least 10 reviewed clips across two classes. The repository does not yet include video-to-pose extraction, so the end-to-end path from ordinary match footage through a trained model is not complete. Raw videos, labels, and pose files stay under ignored `data/` paths.

Vision suggestions are an annotation aid, not verified ground truth. The existing ShuttleSet model remains the validated baseline; the new local model is experimental and should not replace it until evaluated on held-out sessions and players.

Local locations on the setup computer: repository checkout `/Users/faizan/Documents/Codex/rally-lens`; Ollama model store `/Users/faizan/.ollama/models`; project data and review queue under `<repository>/data/` (ignored by Git); project Python environment `<repository>/.venv/` (created by setup, ignored by Git). Re-cloning the repository on another account or computer restores tracked code only. Each machine needs Ollama, its own model download, Python dependencies, and its own local data.

## Use the trained models

From this folder, activate the Python environment and run:

    .venv/bin/python predict.py 'data/dataset_npy/test/Bottom_切球/39_1_23_9_joints.npy' --player bottom

This example predicts drop and unmarked. For a fresh checkout create the environment and fetch the inputs first:

    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
    ./fetch-data.sh
    .venv/bin/python train.py

Tested on macOS with Python 3.14. The fetch script requires curl, shasum and bsdtar with RAR5 support. The archive and extracted skeleton data together occupy about 1 GB. It verifies both input hashes before extraction.

## Task and evaluation

Inputs are pre-segmented strokes with known hitter, 2D COCO joint order, and x/y coordinates normalized to the player's bounding-box diagonal by the upstream preprocessing. The model receives only the hitter's shoulders, elbows, wrists, hips, knees and ankles. The match ID, file name, opponent, shuttle flight, prior shots, and label metadata are excluded from its features. The inference CLI accepts the original two-player arrays and selects the requested hitter.

The split keeps all strokes from each match together. Players may appear in multiple matches. Each model competed against a linear ridge classifier. Selection among the ridge baseline and 25 MLP epochs used validation macro-F1. The reported test metrics use the exported NumPy weights. See artifacts/metrics.json for supports, class metrics, ordered confusion matrices, match IDs, exclusions, and validation comparisons.

Blank backhand annotations are treated as unmarked. The hand model predicts this convention; unmarked is not an independently verified forehand label. Unknown strokes and clips with under 60 percent usable frames are excluded. For hand training we additionally require an unambiguous match/set/rally/shot join and agreement on the stroke family. Detailed shot subtypes are merged in train.py.

## Scope

These are offline classification baselines. Continuous rally event detection, phone-camera generalization, doubles, and technique coaching need separate evaluation. This benchmark provides the contact-centered clip and which player hit. It does not measure how often a system would detect non-strokes or miss a stroke in full-match footage.

## Data credits

- Wang et al., ShuttleSet, professional singles annotations: https://github.com/wywyWang/CoachAI-Projects/tree/main/ShuttleSet
- BST skeleton release, ShuttleSet merged 30-frame dataset_npy: https://github.com/Va6lue/BST-Badminton-Stroke-type-Transformer
- Match-indexed annotation archive distributed by Adapted-HitNet: https://github.com/raneeng/Adapted-HitNet/tree/936c2f84c5f285803ae494084d06110ebad54623/data_prep/shuttleset

The model package contains the training and inference code, learned weights and evaluation, with links and checksums for source data.

### First full-rally hit-count check

On the [Talasila–Roy clip](https://www.youtube.com/shorts/TjsOs5wmWfk), the reviewer counted 11 near-side contacts and confirmed that each appeared once in the candidate replay. The detector produced 11 candidates, with zero misses and zero false alarms on this clip. This check covers hit detection only. Stroke labels and exact contact frames were not reviewed.

### Near-side events in offline replay

Run replay.py with --tracknet and a fixed rear-court camera. The overlay estimates
rally hits separately from possible serves and pickups. A hit may still have
an unknown stroke type. A conflicting serve prediction goes to Review and
does not increment Hits. Event times are relative to the input clip.

The new rules use body position and shuttle flight. They can miss racket-only
scoops or confuse returning the shuttle between points with a serve. A gap
in tracking can also hide incoming flight. These are candidates for review.
Run python3 -m unittest test_events for synthetic regression checks.

### Comparing near-side detection rules

The default replay combines wrist motion and surrounding flight, near-wrist
trajectory reversals and strict contacts. Detections within 0.8 seconds may
be merged, favouring contacts with stronger evidence. This can hide fast
exchanges. Pass --baseline for strict contacts only. Each shuttle replay
also exports an events CSV including merged proposals.

For the reviewed 2–5 minute cut, use --offset 120 --save-tracks tracks.npz
--review Rally-Lens-Events-Labels.csv in addition to --tracknet MODEL.onnx.
Then run python3 benchmark.py tracks.npz Rally-Lens-Events-Labels.csv.
The comparison uses one-to-one matching within 0.4 seconds. These windows
were selected around candidates and used for development, so scores cannot
estimate match-wide accuracy.

### Stroke estimates in the replay

Install numpy, opencv-python, mediapipe and onnxruntime and make ffmpeg available.
Supply a MediaPipe pose landmarker task and a compatible 32-channel TrackNetV3 ONNX model.

    python3 replay.py clip.mp4 pose.task replay.mp4 --tracknet tracknet3_fp32.onnx

The overlay and replay.events.csv include tentative stroke types and backhand
flags for counted hits only. A majority vote over nearby pose windows estimates
stroke type. Low-contact flight conflicts and serve votes can yield Unknown.
The backhand flag requires agreement across all usable windows. The training
data's unmarked class does not establish a forehand. These estimates need
independent stroke labels before they can be scored on continuous footage.

When the three initial votes split, a second pass samples seven distinct
centers and requires four matching votes across at least five valid windows.
Serve conflicts and low-contact vetoes cannot be overridden by this vote.
Overhead is a broad motion estimate based on wrist and elbow elevation.
It does not establish a smash, clear or drop. A question mark in the replay
indicates an estimate. No new weights are trained by the replay.

### Overhead specialist

Run python3 train_overhead.py after fetching data. The specialist uses the
original match splits restricted to labelled clears, drops and smashes.
It selected MLP epoch 9 on validation data and scored 69.4% accuracy and
0.690 macro F1 across 983 test clips. This evaluation assumes a known
overhead family and a segmented clip. Replay accuracy is unmeasured.

For unresolved overhead motions, replay centers pose inference on the highest
visible raised wrist near the swing. It requires two matching votes and a
consistent projected flight direction. Split decisions carry a Possible prefix.
Image-plane direction depends on camera angle. The CSV reports wrist height
above shoulder and relative wrist acceleration in projected torso lengths
and torso lengths per second squared. These are diagnostic proxies only.
Acceleration is sensitive to landmark noise and does not determine shot type.
BH means possible backhand. The original event timestamp stays unchanged.

### Motion ensemble (v9)

Run the following after training the overhead specialist.

    python3 train_motion.py
    python3 compare_motion.py

The second network adds shoulder-relative wrist velocity, acceleration,
reach and elbow extension across 12 resampled poses. Motion is in normalized
clip time. These features do not estimate physical racket speed. The pose
archive lacks continuous shuttle tracks, so the flight check remains a
separate replay step.

Validation macro F1 selected a 75% original / 25% motion probability blend
from five weights. On the same 983 segmented test shots across held-out
matches, accuracy was 69.38% for the original model, 66.63% for motion
alone and 71.52% for the blend (macro F1 0.7113). These results reuse
the v8 test split. They do not measure continuous-video detection.

## Phone browser practice and review

Open mobile/index.html in a modern browser and select the original clip and
matching replay .events.csv. Use the original clip time base, not a slowed
replay. The page reads the simple unquoted CSV emitted by replay.py.
Select events for short half-speed playback. Export corrections before closing
or switching clips. Completed timer sessions use local browser storage
when available. Clearing browser data can remove them.

Practice runs a timer with preset spoken reminders at the start of rest
intervals. It does not infer rally breaks or listen to the microphone.
Speech uses the browser's current system output and can play aloud.
Backgrounding the page pauses the drill. Keep voice disabled if private
audio routing is required.

Run node mobile/test.js for logic tests. To bundle an offline review page
with private media, run the following and keep the output outside Git.

    python3 mobile/pack.py clip.mp4 replay.events.csv ../session.html
