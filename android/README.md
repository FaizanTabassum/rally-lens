# Rally Lens for Android 0.14

## Phase 20 preview

For a player with a number, tap the number as usual. If a distant player has no number, tap their chest. The blue box shows where the pose model will look. Tap the number that appears on your player to start counting. The first tap alone never starts a match in this mode. Tap outside the box to return to the full camera view, then select again. The box stays fixed while the player moves. Replays still include the entire scene.

If **Red shoes** appears at selection, the tracker checks for red near a visible foot before accepting later poses. Hidden feet can pause tracking. A teammate wearing similar shoes can still confuse it. After a lost lock, wait until the players separate and select your player again. This is a phone-only debug preview with the Phase 17 shot classifier.

In the blue box, a fast lunge can take the player outside the expected position. The tracker can recover before its timeout if it sees a unique red-shoe match in two consecutive samples with similar size and position. It clears the motion history after recovery. Counting pauses during ambiguous crossings. The [example clips](../README.md#watch-the-tracker) show the pose and wrist trail.

The swing detector checks for follow-through and left/right arm swaps. It compares yellow motion over time and can flag a short serve when the racket wrist is hidden, the free hand moves and a yellow spot rises from below the shoulders. White shuttles receive no colour assistance, and yellow court details can sometimes mislead the detector. Check replays before counting contacts. Full-frame selection and swing detection are unchanged.

### Camera views and review

The side or diagonal view keeps automatic shot names out of the report until the player confirms them. Select **Save all swings for review** to capture silent replays or turn it off for movement stats. Behind-court mode remembers its own filters. Its **Uncertain** filter includes swings with missing pose coverage. Both modes require network access for the camera pose library and model.

During shot review, choose **Uncertain** to see unresolved replays. **Go to swing** pauses at the saved frame nearest the motion trigger. The trigger can precede or follow racket contact. Tap a suggested label or choose any shot, then tap **Submit**. Suggestions alone do not change the summary. Replays from older versions without a trigger timestamp still play normally.

The phone-only preview uses the existing preview signing key and app ID. From the project root, using the SDK settings below, build it with the locally fitted model. The ordinary build continues to use the small baseline in the repository.

```sh
RALLY_PREVIEW=1 RALLY_STROKES="$PWD/data/phase17/mobile.json" \
  ./android/build-apk.sh "$PWD/data/phase20/RallyLens-Phase20-Preview.apk"
```

See [training and evaluation](../MOBILE_TRAINING.md) for required local inputs and tests.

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
2. Stop and restart a session; check that camera access ends and counters reset.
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
