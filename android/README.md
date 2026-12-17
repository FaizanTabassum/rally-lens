# Rally Lens for Android 0.9

This source build uses dev.rallylens. The app opens directly into a
landscape-only live camera practice screen. It does not import or upload
video files. This build does not ship match footage or keys.

## Build from the repository root

This Mac already has Unity's Android SDK and JDK installed. See [Local machine handoff](../LOCAL_SETUP.md)
for their paths. Set `ANDROID_HOME` and `JAVA_HOME` to those existing locations;
do not install a second SDK/JDK. Install zip if missing and use Bash on macOS or Linux.

    node android/test-live.js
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
