# Rally Lens for Android 0.15

## Phase 21 preview

Tap the number on the player you want to follow. If a distant player has no number, tap their chest. The blue box shows where the pose model will look. Tap the number that appears on your player to start counting. The first tap alone never starts a match in this mode. Tap outside the box to return to the full camera view, then select again. The box stays fixed while the player moves. Replays still include the entire scene.

If **Red shoes** appears at selection, the tracker checks for red near a visible foot before accepting later poses. Hidden feet can pause tracking. A teammate wearing similar shoes can still confuse it. After a lost lock, wait until the players separate and select your player again.

Counting pauses when two poses overlap in the blue box. With **Red shoes** active, the tracker can resume within 650 ms if two consecutive samples show one clear shoe match at a similar size and position. Strongly conflicting shirt colours block recovery. The app clears the motion history before it resumes counting.

An **amber ring and trail** in the live focus box mark a moving yellow shuttle candidate. The ring disappears when the tracker lacks a fresh observation. White shuttles receive no colour assistance. Yellow rackets, clothing and court details can fool the tracker. The gold trail in the [example clips](../README.md#watch-the-tracker) follows the wrist.

The detector uses movement near the hands to help time quick reaches and short serves. A high shuttle near a raised racket or a fast downward swing can put a clip in **Smash attempts**. Check the replay to distinguish a smash from a drop or clear. See the [Phase 21 replay results](#phase-21-shuttle-tracking-and-smash-review).

### Camera views and review

The side or diagonal view keeps automatic shot names out of the report until the player confirms them. Select **Save all swings for review** to capture silent replays or turn it off for movement stats. Behind-court mode remembers its own filters. Its **Uncertain** filter includes swings with missing pose coverage. Both modes require network access for the camera pose library and model.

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

The standard phone build uses dev.rallylens. The app opens directly into a
landscape-only live camera practice screen. It does not import or upload
video files. This build does not ship match footage or keys.

## Build from the repository root

Set `ANDROID_HOME` to an Android SDK with platform 36 and build tools 36.0.0.
Set `JAVA_HOME` to JDK 17 or later. Use Bash on macOS or Linux with zip available.

    node android/test-live.js
    node android/test-replay.js
    node mobile/test.js
    ./android/build-apk.sh

The script verifies android/build/Rally-Lens.apk. It creates a local
debug key on first use. Keep it private. Set RALLY_LENS_DEBUG_KEYSTORE
to reuse an existing compatible debug key. Do not distribute debug builds
as production releases.

## Collaboration handoff

- Edit the live camera tracker in android/assets/. It loads MediaPipe over
  HTTPS and uses wrist-motion heuristics. The laptop v9 model only supplies
  predictions through imported event CSVs.
- Tap a numbered torso after starting. The check mark and skeleton show the
  selected player. Numbers are frame-local selection aids. Up to four poses
  are considered. Re-tap after lost lock or close crossings. Counters cover
  the session, including any manual changes of target. These are motion
  estimates, not confirmed contacts or full stroke classifications.
- The Java host handles camera permission and asset access. Coordinate changes
  here if adding native speech or Wear OS services.
- Use separate feature branches for concurrent changes. Run the JS tests
  and rebuild after merging. Keep private videos and signing files out of Git.

## Device checklist

1. Launch in landscape, grant camera access and verify the pose overlay.
2. Stop and restart a session. Check that camera access ends and counters reset.
3. Deny camera permission and verify the app explains how to retry.
4. Tap a distant unnumbered player, then their number. Check that the overlay aligns with the full image and the saved replay still includes the full court. Try a crossing, tap outside to reset, then confirm the next session starts without a focus box.
5. Compare a short serve, a long follow-through and two quick returns against saved replays. Repeat with both racket hands and with white and yellow shuttles.

## Match reports

Start the camera, tap the player, then choose End match. The
clock starts at first selection and includes periods without tracking.
Keep the same player throughout, including after a lost lock. Backgrounding
the activity also ends capture. The last ten finished reports are kept in
WebView local storage. Clearing app data removes them. The chart groups
candidate swings by elapsed time, including a possibly shorter final bin.
Target visibility estimates tracked time from consecutive pose frames.

## Replay review

Set up match opens a remembered checklist (smashes by default). With no
boxes checked the app skips replay capture. Candidate filters apply only to
replays. The graph still uses the three original swing categories. Underhand
swings after a pause and slower overheads are rough serve and drop candidates.
They may overlap, and a missed swing creates no clip.

The rolling buffer samples silent 640×360 JPEGs from the camera at up to
about 16 fps, limited by the pose loop. Each selected event keeps up to two
seconds before and 1.5 seconds after it, truncated at session boundaries.
Private IndexedDB clips expire with the last ten reports. Review below the
graph or use Replays. Delete requires a second tap. Keep in Gallery encodes
an H.264 MP4 into Movies/Rally Lens through MediaStore on Android 10+.
Saving removes the temporary copy after publication. Record with consent.

Run node android/test-live.js and node android/test-replay.js. On device,
check the first and last clips, portrait-free landscape playback, overlapping
shots, storage-full handling, and Gallery playback after restarting the app.

See [mobile stroke learning](../MOBILE_TRAINING.md) for reviews and training.
