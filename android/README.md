# Rally Lens for Android 0.23

## Import a video

1. On **Home**, tap **Import video**. Choose one recording in the Android file picker. For best compatibility, use an H.264 MP4 saved on the device.
2. Choose the camera angle, racket hand and replay settings. Turn off **Save replays** for stats only. To review **Lift recovery**, use a steady rear view with the player’s feet visible and enable that replay filter.
3. Tap **Open video**. The first frame is paused. Scrub to a rally or use **Play** and **Pause** to find a clear view of your player.
4. Tap the player’s number. **Auto** starts at 0.5× and slows to 0.25× if processed frames are too far apart. You can pause or switch between 0.25×, 0.5× and 1×. Seeking locks after selection to avoid counting a rally twice. The player keeps the same number while out of frame. Counting resumes when the tracker can match them again. Use **Change player** to reset the selection manually.
5. Let the video finish or tap **End match** for a report. Match duration follows the recording from your first selection. Replay times refer to the original video so you can find each swing again.

Keep the app open during analysis. Switching apps pauses playback. Open the app again and tap **Play** to continue. Slower speeds give the detector more time per frame on busy phones.

The picker gives Rally Lens access to the chosen file without requiring camera access. Analysis runs locally. The app needs internet access to load the pose detector and does not upload the recording. The match history omits the source filename and path.

## Set up a match

1. From **Home**, tap **Set up match**. Select the camera angle and racket hand.
2. Turn **Save replays** off for stats only. Turn it on and open **Shot types** to pick clips. The side view captures all swings for later review.
3. Tap **Start camera**. The phone turns to landscape. Tap the number on your player. **Tracking** means the camera sees the player. **Paused** means counting stopped while the match clock continues.
4. Tap **End match** to see the report. Use **Matches** for your recent reports and seven days of activity from the last ten reports. Watch recordings stay separate.

Use **Coach** to start a lift drill. The drill explicitly selects lift replays in setup. Before recording, get permission from everyone in view.

## 0.23 import checks

The focused tracker now compares foot and torso movement during lunges. Two detections with matching feet and torso positions can be treated as one body. A nearby player still blocks a recovery attempt. For a yellow shuttle, the detector checks for a low outward serve when the racket wrist is hidden and a descending approach to a stretched wrist. It also filters some downward arm resets.

We replayed the original videos on a Mac using the Android tracking and swing scripts, identical starting taps and 15 samples per second. Each marked contact could match one movement within 200 ms. Extra triggers can include mistimed strokes. A smash flag includes possible smashes and measures timing only.

| Recording | Version | Frames with a pose | Contacts matched | Extra triggers | Marked smashes flagged | Total smash flags |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Practice, 44 excerpts | 0.22 | 2,449/2,857 | 47/63 | 12 | 5/8 | 8 |
| Practice, 44 excerpts | 0.23 | 2,450/2,857 | 51/63 | 10 | 5/8 | 8 |
| Tournament, 36 excerpts | 0.22 | 1,328/2,753 | 18/62 | 44 | 1/7 | 7 |
| Tournament, 36 excerpts | 0.23 | 1,377/2,753 | 18/62 | 40 | 1/7 | 8 |

Three additional serves and one lift matched in the practice recording. A separate 92-second run on that recording returned 1,155 poses in the 1,373 frames after selection, with 14 triggers and four overhead flags, unchanged from 0.22. Pose coverage alone cannot verify player identity. Both recordings informed development. Some tournament marks were software-assisted. Full games and physical devices still need testing.

## Video review on a Mac

1. Import a rear-view match on the phone. Select **All swings** if you want to check every replay. End the match, then choose **Video review** and **Save request**. This option requires at least one detected movement in a new import.
2. Copy the JSON request and the original, unchanged video to a Mac with the local models set up. The request contains player locations, times, file size, duration and estimates. Keep it private.
3. Double-click `RallyLens-Video-Review.command` from the project folder and select those two files. The result appears next to the request with the suffix `.review.json`. Existing results are never overwritten.
4. Transfer the result back to the phone. Open the same match under **Matches**, then choose **Load results**. Check each suggestion against the replay. The phone keeps manual corrections and only saves a training label when you submit one.

The [development tests](../MOBILE_TRAINING.md#phases-28-and-29-for-android-023) yielded 13 suggestions for 61 practice movements and one for 58 tournament movements.

The Mac uses a one-second window around each detected swing. V-JEPA 2 compares the player’s movement before, during and after the swing. The review also looks for a nearby racket and shuttle turn. A fast overhead can yield a possible smash with no visible racket contact. The review cannot find swings that the phone missed. It leaves weak evidence unresolved.

### Local setup

The Mac review is optional. The APK and repository omit private clips and video model files. The launcher uses FFmpeg on PATH and a Python environment at `data/phase28/env/bin/python` with NumPy, OpenCV, PyTorch and ONNX Runtime. Set `RALLY_REVIEW_PYTHON` to use another interpreter. The following local files are required.

- `data/vjepa2/model.safetensors` for the [frozen video encoder](../research/README.md)
- `data/vision/tracknet.onnx`, `racket-det.onnx` and `racket-pose.onnx` in the same vision directory
- `data/phase29/head.npz` or a compatible classifier specified by `RALLY_REVIEW_HEAD`

To fit a classifier on your own reviewed clips, install scikit-learn and use the [training CSV format](../research/README.md). Include at least three shot families. The fitting command uses the training split. Choose a new output path.

```sh
python -m research.video_review --fit reviewed.csv --head strokes.npz
python -m research.video_review --head strokes.npz request.json match.mp4
```

## 0.22 import checks

A court tracker follows the selected player's torso and feet through lateral steps and lunges. If the main pose detector misses them during an import, a second detector can check a crop along their predicted path. Recovery still requires evidence from the image. The crop alone cannot trigger a swing. A player selected at the far end of the court also has a size limit to reduce switches to people in the foreground. The second detector can cost memory and processing time. If it fails, the main detector continues.

We replayed the opening 92 seconds of a doubles recording on a computer with the packaged phone scripts. At 15 samples per second, the tracker returned a pose on 1,155 of 1,373 frames after one tap, up from 1,107. The longest gap was still 2.47 seconds. Both versions flagged the same four overheads. Of 14 movements in 0.22, the report showed one smash, three possible smashes, one long serve and nine unsure results.

We also ran the tracking and swing logic on 80 focused excerpts with the same starting taps at 15 samples per second. Each contact could match one trigger within 200 ms. A smash flag includes possible smashes and measures timing only.

| Recording | Version | Frames with a pose | Contacts matched | Extra triggers | Marked smashes flagged | Total smash flags |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Practice, 44 excerpts | 0.21 | 2,447/2,857 | 47/63 | 12 | 5/8 | 8 |
| Practice, 44 excerpts | 0.22 | 2,449/2,857 | 47/63 | 12 | 5/8 | 8 |
| Tournament, 36 excerpts | 0.21 | 1,425/2,753 | 18/62 | 43 | 1/7 | 6 |
| Tournament, 36 excerpts | 0.22 | 1,328/2,753 | 18/62 | 44 | 1/7 | 7 |

Most of the tournament coverage drop came from one sequence in which the older tracker followed a much larger body after a crossing. Pausing can avoid a switch, but pose counts alone cannot establish identity. Both recordings informed tracker development. Neither was used to fit or select the [new shot model](../MOBILE_TRAINING.md). Contact detection and smash recall remain weak in doubles. Full games and physical Android performance still need testing.

## 0.21 import checks

With the camera behind the court, **Smash attempts** includes overheads flagged during the swing or by the follow-through. An early trigger can change category without adding a second swing. If the stroke model and movement disagree, check the replay. For example, **smash or clear?** means the movement looked like a smash and the model suggested a clear. **Possible serve** requires a service motion after a break and a model vote for a serve. Review decisions take priority in the shot summary. The movement chart still describes the recorded motion.

For a fixed rear view the report also shows how often you moved halfway back after wide swings with enough continuous tracking. This includes movements from any stroke. Staying wide can be appropriate in doubles. The lift drill still needs confirmed lifts.

We ran the scripts packaged in both phone APKs on identical recorded pose and colour inputs for the first 92 seconds of one doubles video. The player was selected once near the start. Each rate used a separate pass of the pose detector. The four overheads were identified by inspecting the video, and this same footage guided development.

| Samples per second | Frames with a pose, 0.20 → 0.21 | Longest gap, 0.20 → 0.21 | Overheads flagged, 0.20 → 0.21 |
| --- | --- | --- | --- |
| 10 | 632 → 757 of 915 | 4.9 → 2.5 s | 0 → 4 |
| 15 | 618 → 1,107 of 1,373 | 11.3 → 2.5 s | 0 → 4 |
| 24 | 1,285 → 1,843 of 2,197 | 6.1 → 2.5 s | 1 → 4 |

Coverage measures how often the tracker returned a pose after the tap. It cannot establish that every pose belonged to the intended player. At 15 samples per second, 8 of the 14 detected movements remained unresolved. At 24 samples per second the model suggested clears for two of the four overheads.

In a separate desktop replay of focused excerpts containing marked smashes, a motion flag fell within 200 ms of 5 of 8 practice marks and 1 of 7 tournament marks at 15 samples per second. The tournament excerpts also produced one unmatched smash flag. These checks used a moving focus crop without the wider search pass. They measure timing overlap. The selected player and shuttle contact still need verification. These are desktop checks on familiar recordings. Phone performance and reliability over full games remain unverified.

## 0.19 tracking checks

These local development checks use cached poses and matching camera pixels from 44 practice and 36 tournament excerpts. To test recovery, remove detections for one second at two different offsets, then compare the resumed torso centre with the earlier uninterrupted track. The comparison requires an existing reference track shortly after return. The same excerpts are reused at 15 and 30 samples per second. These are simulated interruptions, with no independent identity labels or live phone timing.

| Source | 15 fps returns | 30 fps returns | Previous version |
| --- | ---: | ---: | ---: |
| Practice | 61/70 | 67/71 | 0/141 |
| Tournament | 27/36 | 31/35 | 0/71 |

Across those tests 186 of 212 trials recovered within the first second after the gap. The other 26 stayed unconfirmed in the comparison window. All compared returns were within a quarter of a torso length of the reference. The full-court search outside a focus crop was tested separately with simulated camera inputs.

On uninterrupted 30 fps excerpts, contacts matched within 200 ms improved from 46 to 48 of 63 on practice footage and from 12 to 15 of 62 on tournament footage. Unmatched detections stayed at 20 for practice and increased from 43 to 49 for tournament footage. Greater tracking coverage also exposes more noisy swings. Review the suggested contacts before using them for coaching.

## Phase 22 · Recovery after a lift

1. Fix the camera behind the court. Keep the player and their feet in view. Choose **Behind court** and check **Lift recovery**. This saves silent replays of substantial sideways movements, including swings that might turn out to be other shots. You can leave the other replay filters unchecked.
2. Tap the same player and record a series of lifts. Leave space for a second shot after each lift. Select **End match**, then **Review movements**. Watch each replay, select the shot you saw and tap **Submit**. A model suggestion alone does not count.
3. After three confirmed lifts from one player selection, the report shows the number of halfway returns and suggests a six-feed drill. **Watch lifts and review more** opens the evidence. Changing labels or removing clips updates the summary. A new selection starts another group. If there are multiple groups the report uses the one with the most confirmed lifts.

**Halfway back** measures sideways torso movement toward the position seen 0.59–0.81 seconds before the trigger. The player must move at least 0.8 torso lengths in the image. The tracker looks for a sustained halfway return in the following 1.2 seconds. It drops incomplete windows, overlapping swings, ambiguous crossings and large gaps or jumps. **Stance narrowed** requires a sustained 30% decrease in visible ankle spacing relative to torso size after a wide stance. Missing ankle evidence leaves the timing blank. These comparisons cannot determine whether a player covered the correct lane. In doubles, check the partner and the next shot before changing position.

The coaching logic runs on the phone. It keeps recent positions in memory and adds only the two timings and a selection number to eligible replay records. Existing replay and training settings still apply. Side view and stats-only sessions do not generate recovery coaching.

### Shuttle trail

In the focus box, **Yellow shuttle** remains the default. A high yellow spot and visible rising arm can now flag a jumping overhead for smash review. **White · preview** looks for a moving bright patch with a consistent path. It affects only the overlay. White objects and camera movement can produce false trails. The rest of the swing detector continues to use pose motion in that mode.

### Local replay checks

On the existing 44 practice excerpts at 30 samples/s, 46 of 63 marked contacts matched within 200 ms, up from 45. Unmatched triggers stayed at 20. At 15 samples/s the count rose from 44 to 45 with 11 unmatched triggers. The smash filter found four of eight marks at both rates. The 36 tournament excerpts retained their earlier trigger counts. These are development checks on familiar recordings.

Eight practice lifts had usable movement windows at 30 samples/s and seven at 15. Only one tournament lift qualified per rate. The analysis used existing reference labels and combined separate excerpts. A live phone session requires user confirmation within one player selection. Live speed, identity through a full match and white shuttle accuracy remain unverified.

Run `node android/test-recovery.js`, `node android/test-live.js`, `node android/test-replay.js` and `node mobile/test.js`. On a phone, verify the drill appears after three confirmed lifts and disappears if one of those three is corrected. Check that the images are aligned after a pause and that a side-view session has no coaching card.

## Tracking and replay setup

Tap the number on the player you want to follow. If a distant player has no number, tap their chest. The blue box shows where the pose model will look. Tap the number that appears on your player to start counting. The first tap alone never starts a match in this mode. Before selecting, tap outside the box to reset focus. After selection, use **Change player** to unlock it. Replays still include the entire scene.

### Returning to the court

The selected number stays reserved for the match. When tracking pauses, the timer keeps going and no new swings are counted. Wait for your number and the skeleton to return. Camera taps cannot accidentally switch players. **Change player** clears the selection and starts a new coaching group on the next tap. The match totals continue.

For short gaps the tracker uses motion, size and clothing. Distinctive red footwear can also help separate similar shirts. The focus box follows a distant player during video imports. After a longer absence it checks torso and shorts colours, size, competing players and visible shoe cues over three consecutive detections. If a focus crop stays empty the camera also checks the wider court. Selection data stays in memory and clears on a player change or when the match ends. Similar outfits, poor lighting or an obstructed player can still cause a missed return or a wrong match. Use **Change player** if that happens.

The existing pose classifier works on completed swing windows in a local worker. If the worker fails or takes too long, the camera thread completes the prediction before replay filtering or the match report. The video encoder in research is a separate desktop experiment.

An **amber ring and trail** in the live focus box mark a moving yellow shuttle candidate. The ring disappears when the tracker lacks a fresh observation. White shuttles receive no colour assistance. Yellow rackets, clothing and court details can fool the tracker. The gold trail in the [example clips](../README.md#watch-the-tracker) follows the wrist.

The detector uses movement near the hands to help time quick reaches and short serves. A high shuttle near a raised racket or a fast downward swing can put a clip in **Smash attempts**. Check the replay to distinguish a smash from a drop or clear. See the [Phase 21 replay results](#phase-21-shuttle-tracking-and-smash-review).

### Camera views and review

The side or diagonal view keeps automatic shot names out of the report until the player confirms them. Turn on **Save replays** to capture silent replays or turn it off for movement stats. Behind-court mode remembers its own filters. Its **Uncertain** filter includes swings with missing pose coverage. Both modes require network access for the camera pose library and model.

During shot review, choose **Uncertain** to see unresolved replays. **Go to swing** pauses at the saved frame nearest the motion trigger. The trigger can precede or follow racket contact. Tap a suggested label or choose any shot, then tap **Submit**. Suggestions alone do not change the summary. Replays from older versions without a trigger timestamp still play normally.

To build a separate preview with the public baseline classifier, use the SDK settings below and run the following command from the repository root.

```sh
RALLY_PREVIEW=1 ./android/build-apk.sh "$PWD/android/build/Rally-Lens-Preview.apk"
```

The preview uses a separate app ID. The timing tests below exercise the tracker before shot classification.

## Phase 21 shuttle tracking and smash review

The Android focus box now shows a short amber trail for a moving yellow shuttle candidate. The detector separates yellow objects, rejects large patches and checks movement near the hands. A quick reach can count when the racket wrist is hidden. On overlapping poses, a red-shoe lock can pause and recover after two clear samples. A conflicting shirt colour blocks recovery. The tracker runs before the existing shot classifier.

### Contact timing

Each match pairs one swing trigger with one marked contact within 200 ms. Extras include false alarms and mistimed swings. The two rates replay the same excerpts. Compare each row separately.

| Recording | Samples/s | Phase 20 matches | Phase 21 matches | Phase 20 extras | Phase 21 extras |
|---|---:|---:|---:|---:|---:|
| 44 practice clips | 15 | 44/63 | 44/63 | 11 | 11 |
| 44 practice clips | 30 | 45/63 | 45/63 | 20 | 20 |
| 6 tournament clips | 15 | 3/8 | 4/8 | 5 | 7 |
| 6 tournament clips | 30 | 0/8 | 4/8 | 8 | 6 |
| 30 additional tournament clips | 15 | 8/54 | 12/54 | 35 | 27 |
| 30 additional tournament clips | 30 | 7/54 | 8/54 | 43 | 37 |

The 44 practice clips combine the earlier 8 development and 36 additional clips. At each rate the two versions matched the same number of contacts in each group. On the six tournament clips, the tracker lost the player one fewer time at each rate. The 15 Hz run also produced two more unmatched triggers. On the 30 additional clips, only 26 acquired the player at either rate. Their 54 contact marks were made with software assistance and remain a separate, less certain comparison.

### Smash review

Both versions timed three of eight marked practice smashes at each rate. The **Smash attempts** replay filter included one of those three in Phase 20 and all three in Phase 21. At 15 Hz it also flagged two other contacts. At 30 Hz it included one unmatched swing. Five marked smashes still had no matching trigger. On the additional tournament clips, the new filter missed all seven marked smashes at both rates.

### Test limits

These are desktop regression tests on two familiar recordings. We used the results to refine the tracker. Both versions received the same pose estimates, 1280 × 720 video crops and scripted taps at each rate. The scripts tried to select the player during the first 400 ms and never selected again after a loss. Replaying the packaged detector reproduced the source results. The test does not measure shuttle position accuracy, identity accuracy, shot classification or live Android speed.

Run `node android/test-live.js` for overlap recovery, shirt conflicts, moving and static yellow patches, hidden wrists and overhead replay selection. Run `node android/test-replay.js` for replay and review behaviour.

## Standard phone build

The standard phone build uses dev.rallylens. The app opens on Home. The live camera and landscape recordings use landscape. Portrait recordings stay upright. This build does not ship match footage or keys.

## Build from the repository root

Set `ANDROID_HOME` to an Android SDK with platform 36 and build tools 36.0.0.
Set `JAVA_HOME` to JDK 17 or later. Use Bash on macOS or Linux with zip available.

    node android/test-live.js
    node android/test-replay.js
    node android/test-recovery.js
    node mobile/test.js
    ./android/build-apk.sh

The script uses `artifacts/mobile.json` by default. Set `RALLY_STROKES` to an absolute model path to override it. The published 0.23 test APKs use `RALLY_STROKES="$PWD/data/phase27/mobile.json"` from the project root. The optional V-JEPA experiment runs separately on a computer.

The script verifies android/build/Rally-Lens.apk. It creates a local
debug key on first use. Keep it private. Set RALLY_LENS_DEBUG_KEYSTORE
to reuse an existing compatible debug key. Do not distribute debug builds
as production releases.

## Collaboration handoff

- Edit the shared camera and video tracker in android/assets/. It loads MediaPipe over
  HTTPS and uses wrist-motion heuristics. The laptop v9 model only supplies
  predictions through imported event CSVs.
- Tap a numbered torso after starting. The selected number and skeleton
  identify the tracked player. Up to four poses are considered. Wait for
  re-entry or use **Change player**. Counters cover
  the session, including any manual changes of target. These are motion
  estimates, not confirmed contacts or full stroke classifications.
- The Java host handles camera permission, the Android video picker and asset access. Coordinate changes
  here if adding native speech or Wear OS services.
- Use separate feature branches for concurrent changes. Run the JS tests
  and rebuild after merging. Keep private videos and signing files out of Git.

## Device checklist

1. Launch in portrait, open setup, start the camera and grant camera access. Check that the view rotates to landscape and the pose overlay aligns.
2. Stop and restart a session. Check that camera access ends and counters reset.
3. Deny camera permission and verify the app explains how to retry.
4. Tap a distant unnumbered player, then their number. Check that the overlay aligns with the full image and the saved replay still includes the full court. Try a crossing and a long exit. Check the number when you return. Tap outside the player and verify it stays selected, then use **Change player** and verify the next session starts without a focus box.
5. Compare a short serve, a long follow-through and two quick returns against saved replays. Repeat with both racket hands and with white and yellow shuttles.
6. Deny camera permission, cancel the video picker once, then import a portrait and a landscape recording. Seek to a known time before selecting. Pause, switch apps, resume and confirm replay times at two speeds. Check both End match and automatic completion, then start a fresh camera session.

## Match reports

Start the camera or open a recording, tap the player, then choose End match. The
clock starts at first selection and includes periods without tracking.
Keep the same player throughout, including after a lost lock. Switching apps ends live capture and pauses imported video. The last ten finished reports are kept in
WebView local storage. Clearing app data removes them. The chart groups
candidate swings by elapsed time, including a possibly shorter final bin.
Target visibility estimates tracked time from consecutive pose frames.

## Replay review

**Set up match** remembers your checklist (smashes by default). To skip capture,
turn off **Save replays**. This keeps your shot choices for the next session. Candidate filters apply only to
replays. The graph still uses the three original swing categories. Underhand
swings after a pause and slower overheads are rough serve and drop candidates.
They may overlap, and a missed swing creates no clip.

The rolling buffer samples silent 640×360 JPEGs from either video source at up to
about 16 fps, limited by the pose loop. Each selected event keeps up to two
seconds before and 1.5 seconds after it, truncated at session boundaries.
Private IndexedDB clips expire with the last ten reports. Review below the
graph or use Replays. Delete requires a second tap. Keep in Gallery encodes
an H.264 MP4 into Movies/Rally Lens through MediaStore on Android 10+.
Saving removes the temporary copy after publication. Record with consent.

Run node android/test-live.js and node android/test-replay.js. On device,
check the first and last clips, portrait and landscape playback, overlapping
shots, storage-full handling, and Gallery playback after restarting the app.

See [mobile stroke learning](../MOBILE_TRAINING.md) for reviews and training.
