# Android 0.9 stroke learning

Select All swings and review each replay before keeping or deleting it.
Choose the actual stroke and optionally its side, then press Correct or Submit.
Use unsure to retract a label. Poor coverage permits stats edits only. The
graph still counts motion candidates. The additional stroke list uses the
network and your edits. A missed event cannot be recovered by this classifier.

## On-device data

The selected player's 12 joints are sampled over roughly one second around
the candidate and normalized around the hips by visible body size. The app
stores a 12 × 24 array with the temporary replay. Reviewed arrays, labels
and stroke side are stored separately in Android/data/dev.rallylens/files/reviews.
Revising a review overwrites the same ID. Deleting the video does not delete
a submitted training record. These records outlast the ten-match history.
No frames or names are included in USB sync. Clearing app data removes local
history and corrections. Previously pulled copies remain on the laptop.

## Training

Use the dependencies from requirements.txt, Node for tests, and the same Android
SDK/JDK as the APK build. Use the original ShuttleSet data folder containing
labels.zip and dataset_npy. For the baseline run

    python train_mobile.py --data data
    python -m unittest test_mobile_model
    node android/test-live.js
    node android/test-replay.js

The original split includes repeated players. Here matches 39, 40 and 42
are test only. All matches featuring those six players are excluded from
training and validation. Training and validation are match-disjoint.
The three candidates use a dense network, a temporal convolution and a
temporal convolution over joint coordinates plus graph neighbour averages.
Validation macro F1 picks the epoch and architecture. See
artifacts/mobile_metrics.json for supports, class metrics and confusion
matrix (true rows, predicted columns). The score threshold is 0.70, not a
calibrated probability. The additional rapid-exchange guard only runs during
live inference. These tests cover pre-segmented singles clips; event timing,
doubles, camera angles and amateur movement can all affect phone performance.

With USB debugging authorized, import reviewed skeletons and run the comparison:

    python mobile_reviews.py --pull --train --build --data data

This Mac's existing environment and data are ../work/stroke-lab/.venv/bin/python
and ../work/stroke-lab/data relative to the repo. Set ANDROID_HOME and JAVA_HOME
per LOCAL_SETUP.md. USB pull updates matching IDs in trainer/private/mobile.
Only the twelve supported classes train the network. Side labels, pickup,
no hit and unsure are excluded. At least 30 earlier reviews across three
or more matches and 20 across the two latest matches with at least two
classes are needed. Recent matches are withheld. A candidate APK is built
only when personal macro F1 improves, personal accuracy does not fall, and
professional validation macro F1 falls by at most 0.01. Check comparison.json
in trainer/private/mobile/candidate before using trainer/private/mobile/personal.apk.
No automatic installation. The baseline ships by default.
