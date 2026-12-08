# Rally Lens · laptop stroke models

Two supervised classifiers trained on professional singles stroke clips on a Mac. One predicts 12 stroke families. The other predicts the dataset's backhand flag. The weights, scaler, classes, and layer biases are stored in plain NumPy archives.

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
