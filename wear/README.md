# Rally Lens on Wear OS

Use the paired 0.22 APKs. Both use dev.rallylens and must share a signing certificate.
The standalone watch recorder requires both sensors. Wear the watch on the racket wrist.
Tap the wrist selector, then Start match. The ongoing notification returns to the recorder.
Tap **End match**, then **End and save** to finish the recording. **Keep playing**
or Back returns to the counter without interrupting the recording. The watch keeps
the compressed CSV in private storage. The app requests 100 Hz from each
sensor. Actual timestamps and intervals are in nanoseconds. A and G denote accelerometer
(including gravity, m/s²) and gyro (rad/s). The first comment contains device, wrist,
display rotation, epoch and monotonic origin. The final comment summarizes the session.

Sessions → Send to phone queues a Wear Data Layer asset. Open Watch on the phone and
tap Check for sessions to refresh. Verify the date and sample count before deleting the
watch copy. The phone removes the queued asset after validating and saving the file.
Both devices retain independent copies until explicitly deleted. Export CSV on the
phone uses the system file picker. A watch deletion does not cancel a queued transfer.

Wrist counts use provisional thresholds and quiet reset. They include some practice
swings and may miss fast exchanges. There is no racket speed or shot-type classifier
on the watch. Phone camera capture and wrist recordings start separately. Timestamps
are for future alignment, without clock offset or drift correction yet. Screen-off
recording uses a foreground service and partial wake lock. Stop before three hours or
about 64 MiB compressed. A killed process may leave an incomplete file.

## Build and install

Use Gradle 8.11.1, JDK 17 and Android SDK 36. Create a local debug key first with
android/build-apk.sh or point RALLY_LENS_DEBUG_KEYSTORE at a compatible private key.
From wear/ run

    gradle :watch:assembleDebug :phone:assembleDebug

Install phone/build/outputs/apk/debug/phone-debug.apk on the phone. The older standalone
phone build lacks the Data Layer. Use install-watch.command from this directory on the
Mac, or install watch/build/outputs/apk/debug/watch-debug.apk over wireless ADB.
The pairing and connection ports differ. Never send the PIN in chat.

## Checks

From the repo root run

    mkdir -p /tmp/rl-watch-tests
    javac -d /tmp/rl-watch-tests wear/shared/dev/rallylens/SessionFile.java wear/watch/src/main/java/dev/rallylens/Burst.java wear/tests/RecorderTest.java
    java -ea -cp /tmp/rl-watch-tests dev.rallylens.RecorderTest

Device trial: record 20 seconds still, then ten swings with pauses. Let the display
sleep for 30 seconds, stop, send and export. Check sample gaps, elapsed duration and
candidate count. Repeat once with the phone disconnected during recording.
