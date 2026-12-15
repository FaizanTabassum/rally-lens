# Rally Lens for Android 0.4

This source build uses dev.rallylens. The app opens directly into a
landscape-only live camera practice screen. It does not import or upload
video files. This build does not ship match footage or keys.

## Build from the repository root

Set ANDROID_HOME to an SDK containing platform 36 and build-tools 36.0.0.
Set JAVA_HOME to JDK 17. Install zip and use Bash on macOS or Linux.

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
- Edit the one-player camera tracker in android/assets/. It loads MediaPipe
  over HTTPS and uses wrist-motion heuristics. The laptop v9 model only
  supplies predictions through imported event CSVs.
- The Java host handles camera permission, file selection and asset access.
  Coordinate changes here if adding native speech or Wear OS services.
- Use separate feature branches for concurrent changes. Run the JS tests
  and rebuild after merging. Keep private videos and signing files out of Git.

## Device checklist

1. Launch in landscape, grant camera access and verify the pose overlay.
2. Stop and restart a session; check that camera access ends and counters reset.
3. Deny camera permission and verify the app explains how to retry.
