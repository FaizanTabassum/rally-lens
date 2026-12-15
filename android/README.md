# Rally Lens for Android 0.5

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
