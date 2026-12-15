# Rally Lens for Android 0.3

This source build uses dev.rallylens. The earlier Rally Play preview was
a separate demo package. This build does not ship match footage or keys.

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

- Edit shared Review, Practice and Progress screens in mobile/. The build
  stages them automatically. The Android dashboard opens the camera screen
  in another activity instance. Android Back returns to the dashboard.
- Edit the one-player camera tracker in android/assets/. It loads MediaPipe
  over HTTPS and uses wrist-motion heuristics. The laptop v9 model only
  supplies predictions through imported event CSVs.
- The Java host handles camera permission, file selection and asset access.
  Coordinate changes here if adding native speech or Wear OS services.
- Use separate feature branches for concurrent changes. Run the JS tests
  and rebuild after merging. Keep private videos and signing files out of Git.

## Device checklist

1. Open the live tracker, grant camera access and verify the overlay.
   Return with Android Back and check camera shutdown.
2. Open the original clip and corresponding events CSV. Correct an event
   and copy the CSV. Reopening the app can discard unsaved edits.
3. Complete a timed drill and check Progress. Voice reminders depend on
   WebView speech support and current output routing. They are not live
   technique feedback. Watch integration remains pending.
