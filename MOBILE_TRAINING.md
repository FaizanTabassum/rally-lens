# Android stroke learning

## Phases 28 and 29 for Android 0.23

The phone retains the Phase 27 classifier. Changes to the focused tracker and shuttle detection affect which movements reach that classifier. See the [timing results](android/README.md#023-import-checks) and [Mac review instructions](android/README.md#video-review-on-a-mac).

For the optional Mac pass, we refit a balanced logistic regression on 41 reviewed clips from earlier tutorials, drills, serves, singles and doubles. The video encoder stayed frozen. We took the difference between early, contact and follow-through features to reduce the influence of the court background. Neither evaluation recording supplied training clips. Both recordings informed detector and review rules, so the figures below are development results.

| Input to the Mac review | Detected movements | Suggestions | Suggestions matching the reference | Unresolved |
| --- | ---: | ---: | ---: | ---: |
| 44 practice excerpts | 61 | 13 | 13 | 48 |
| 36 tournament excerpts | 58 | 1 | 1 | 57 |

The practice suggestions included five smashes, five serves, two clears and one lift. We grouped serve types together for scoring. The tournament suggestion was a smash. The review ran on original video windows around detected movements. A suggestion needed a reference contact within 200 ms and the correct shot family to count as a match. Most movements received no label, and the review could not recover missed contacts. A trial on fresh recordings is needed to estimate how often these suggestions will be correct elsewhere.

## Phase 27 phone classifier for Android 0.22

We trained three temporal networks for 44 epochs each using 19,999 verified windows from 25 training matches and 15 eligible strokes from a separate reviewed demonstration. Two networks use 52 features per frame, including arm direction, reach and wrist velocity. The third uses joint positions with camera augmentation. The five validation matches determined the network combination, class bias and temperature. The selected pair combines the new arm-motion network with one previous pose network. Neither of the two import test videos was included in fitting or selection.

| Pre-cut shots from six held-out players | 0.21 | 0.22 |
| --- | ---: | ---: |
| Correct first choice | 1,198/1,775 | 1,215/1,775 |
| Smashes identified | 147/198 | 150/198 |
| Smash precision | 69.0% | 68.8% |
| Correct at scores of 0.70 or higher | 768/927 | 795/974 |

At the 0.70 cutoff, the new model answered 47 more cases and accuracy on those it answered fell from 82.8% to 81.6%. On a separate practice recording, 55 of 65 supported marks yielded usable pose windows. Both models got 19 first choices and 29 top-two suggestions right on these 55 windows, grouping serve types. A pre-cut shot gives the model the contact time. See the [import checks](android/README.md#022-import-checks) for missed contacts and extra triggers.

Use the Phase 17 inputs, the Phase 17 phone export and a prepared demonstration directory. The local training assets are excluded from the repository. Omitting the optional demonstrations changes the training set.

```sh
python -m research.phone_motion --fit --demos "$REVIEWED_DEMOS"
python -m research.verify_mobile data/phase27/mobile.json
python -m unittest research.test_phone_motion
node android/test-live.js
```

The exported model is `5d7d9d2707c2`. The JavaScript and Python inference parity check passed on all 1,775 examples.

## Phase 20 doubles recovery and serve timing

In focused mode a player who moves outside the usual tracking radius can be picked up again before the 650 ms timeout. Recovery requires a unique red-shoe candidate in two consecutive samples. The tracker checks position, size and separation from other players, then starts a fresh motion history. The detector also compares yellow motion over at least 50 ms for turns and watches the free hand during compact serves. The Phase 17 shot classifier stays unchanged.

Both versions ran on identical desktop pose estimates and 1280 × 720 video crops at each rate. A match pairs one trigger and one reference contact within 200 ms. Each trigger can count once. Extras include both false alarms and mistimed swings. The same clips appear at each rate.

| Clips | Samples/s | Phase 19 matches | Phase 20 matches | Phase 19 extras | Phase 20 extras |
|---|---:|---:|---:|---:|---:|
| 8 development | 15 | 13/17 | 13/17 | 1 | 1 |
| 36 additional | 15 | 30/46 | 31/46 | 10 | 10 |
| 6 tournament | 15 | 3/8 | 3/8 | 5 | 5 |
| 8 development | 30 | 7/17 | 12/17 | 8 | 6 |
| 36 additional | 30 | 27/46 | 33/46 | 15 | 14 |
| 6 tournament | 30 | 0/8 | 0/8 | 6 | 8 |

At 30 samples/s, matched serves rose from four to seven of 11 on the additional clips. Both marked smashes in those clips were still missed. The tracker returned 35 more poses on the tournament clips at that rate, with two more unmatched triggers. The number of lost locks stayed the same. More poses do not guarantee the correct player.

These are regression checks on familiar footage. The first two sets share a recording. The [demonstrations](README.md#watch-the-tracker) show selected examples. Trigger timing, identity tracking over a full game and shot classification require separate testing. Live Android performance remains unverified. Run `node android/test-live.js` for fast movement, overlap, missing evidence and left- and right-handed serve checks.

## Phase 19 focused swing timing

The phone reuses the focus crop to look for a small yellow patch near the racket wrist. Movement followed by a turn or disappearance can support a short swing. A change in shoulder orientation clears the motion history. After a swing, a second wrist movement needs fresh flight evidence or a later starting point to avoid counting the follow-through. The app keeps the Phase 17 classifier. These measurements cover trigger timing only.

The desktop simulation used 1280 × 720 video and the Phase 18 selection procedure below. The new rules were fixed after eight personal excerpts. The 36 additional excerpts come from the same recording. For those clips, estimate a starting tap from the first tracked foot position and move it up 47 pixels at 640 × 360. Keep missed selections and lost tracks in the score. Compare both versions with identical inputs at each rate. Pair each reference with at most one unused trigger within 200 ms. Extra triggers can include shots outside that window.

| Clips | Pose samples/s | Phase 18 matches | Phase 19 matches | Phase 18 extras | Phase 19 extras |
|---|---:|---:|---:|---:|---:|
| 8 development | 15 | 9/17 | 13/17 | 11 | 1 |
| 36 additional | 15 | 18/46 | 30/46 | 26 | 10 |
| 6 tournament | 15 | 1/8 | 3/8 | 6 | 5 |
| 8 development | 30 | 7/17 | 7/17 | 13 | 8 |
| 36 additional | 30 | 20/46 | 27/46 | 30 | 15 |
| 6 tournament | 30 | 1/8 | 0/8 | 4 | 6 |

At 15 samples/s the packaged detector reproduced the development implementation's trigger times and candidate lists on all 50 saved pose tracks with the original crop pixels. At 30 samples/s the tournament player was lost in four clips and never selected in one other clip. The preview still needs live phone testing, including different shuttles, camera angles and frame rates. Run `node android/test-live.js` for focused motion, cooldown, mirrored hands, player selection and crop integration.

## Phase 18 player selection

The phone applies the desktop far-court crop idea with one fixed square per tap. The square is 45% of the image height. After pose estimation the app maps joints back to the full frame before measuring swings and collecting review examples. A strong red shoe signal at selection enables a footwear check while that player is locked. The preview uses the unchanged Phase 17 model.

For a local regression check, sample the existing eight personal and six tournament excerpts at 15 Hz and 1280 × 720. Use the same starting torso tap for both paths. Run the full-frame task on the first frame, then apply the focus window. Allow selection through the first 0.4 seconds. Do not reselect after a lost lock. Compare the packaged scripts with the source using the same pose arrays and crop pixels.

| Far player | Initial selections with full frame | With focus | Frames returning a pose with focus | Lost locks |
|---|---:|---:|---:|---:|
| Personal | 0/8 | 8/8 | 579/742 | 2 |
| Tournament | 0/6 | 5/6 | 159/363 | 3 |

These were scripted taps on familiar clips using desktop MediaPipe. Frames include startup and the time after a lost lock. Coverage alone cannot confirm identity. In the personal clips, the app produced 20 wrist triggers. Nine matched a marked contact within 200 ms, with one match allowed per contact. It missed eight of the 17 contacts and produced 11 unmatched triggers. This test measures timing only. Live camera throughput and tracking over an entire game remain unverified.

Run `node android/test-live.js` for the synthetic focus, occlusion and coordinate tests. The desktop doubles replay uses `research.match_review.review_path` to mark possible shuttle positions in amber. Each added point needs one moving yellow candidate within five pixels of a smooth short gap on the 640 × 360 map. Recovered points stay out of training, scoring and racket evidence. Run `python -m unittest research.test_match_contacts` for those checks.

## Phase 17 phone preview

The training command uses the verified training poses in `data/strokes/checked.npz`, the desktop teacher in `data/strokes/current.json`, the earlier preview under `data/temporal-mobile/candidate`, and the existing ShuttleSet split archives and labels. It keeps the six test players out of training and model selection. The three candidate fits vary the contact timing and apply different combinations of whole-window camera tilt, aspect change and soft labels from the teacher. Selection on the five validation matches limits the phone to four temporal networks, balances accuracy with macro F1 and the five target families, and calibrates scores using validation log loss.

```sh
python -m research.phone_returns --fit
python -m research.verify_mobile data/phase17/mobile.json
python -m unittest research.test_phase17 research.test_temporal_mobile
node android/test-live.js
node android/test-replay.js
```

| Metric on 1,775 preselected shots | Earlier preview | Phase 17 |
|---|---:|---:|
| Correct first choice | 1,182 | 1,198 |
| Correct among scores at least 0.70 | 723 / 883 | 768 / 927 |
| Correct among two suggestions below 0.70 | 696 / 892 | 663 / 848 |
| Mean F1 for drive, push, block, drop and net shot | 60.3% | 61.7% |

These are pose-window tests. The live app also needs a detected swing, a continuous player lock and adequate pose coverage. Rapid exchanges suppress serves. For footage from the side, use manual confirmation. Preview reviews are stored under `Android/data/dev.rallylens.preview/files/reviews`. A manual mishit is a review label outside the 12 trained classes.

## Desktop doubles comparison

Run `python -m research.court_returns` after the Phase 16 benchmarks and the two local match 10 visual checks. The comparison leaves contact times and court sides fixed. The trial uses tape-relative height, approach, return and gaps. Only the development folds set the override threshold. The original labels remain in `hint`, and alternatives appear in `trial` in the generated `court-results.json`. The main tournament check regressed from 22 to 18 correct across 32 supported marks, so the trial is for review only.

## Reviewing swings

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
