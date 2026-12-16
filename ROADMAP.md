# Rally Lens · Badminton coaching roadmap

Build an open-source badminton companion that helps a player practise, hear a useful cue between rallies, and see whether it helped. [BaselineTennisAI](https://www.aibaseline.app/) informs the coaching, progress and community features. Rally Lens will connect those features to court video, wrist motion and spoken feedback.

## Current foundation

V9 provides offline replay, event detection and experimental shot estimates. The 71.5% result covers 983 preselected overhead clips across three classes. It does not establish live accuracy. The [app branch](https://github.com/FaizanTabassum/rally-lens/tree/feature/training-loop) includes a live camera, replay review and a standalone Wear OS recorder. Clock alignment and live coaching are still open.

## First release · One player, one drill

Start with the Galaxy S25 Ultra, Galaxy Watch 6 Classic on the racket wrist and Bluetooth earphones paired to the phone. Keep the phone usable by itself. Target other Wear OS watches through sensor capability checks and per-device calibration.

### Video classification research

- [x] Add a frozen V-JEPA 2 feature extractor and a supervised linear probe on the app branch.
- [ ] Compare video, pose and combined features on identical reviewed clips from unseen players and matches.
- [ ] Score the hitter tracker and contact detector separately on continuous rallies. Measure misses, false alarms and timing errors before reporting end-to-end accuracy.

### 1. Record a synchronized practice session — next

- [ ] Build the Android Practice screen with a rear-court framing guide, player selection, racket hand, watch status, audio test and one Start / Stop control. Allow a guest session without registration.
- [ ] Build the Wear OS recorder for three-axis accelerometer and gyroscope samples. Save timestamps, units, wrist side, orientation, device model and actual sample intervals. Buffer locally during disconnects.
- [ ] Estimate clock offset with repeated phone–watch exchanges, check drift throughout the session and align samples to camera frame timestamps. Flag gaps and poor synchronization. Keep recordings private by default with export and delete controls.
- [ ] Demonstrate a ten-minute drill with one reconnect. Compare visible calibration motions near the start and end against sensor peaks. Target median alignment error below 100 ms. Verify the phone-only path and export a replay with scrub-linked sensor traces.

### 2. Recognize swings and deliver a live earphone cue

- [ ] Start with repeated overhead drills. Use recent watch motion to propose swings and camera evidence to check contact. Separate serves, pickups, missed swings and rally hits. Use unknown when evidence conflicts.
- [ ] Collect consented, synchronized examples from multiple players. Keep professional video for visual training. Pair watch data only with recordings made at the same time. Compare phone, watch and combined performance on held-out players and devices.
- [ ] Run a lightweight cue engine on the phone. Start with one observable pattern, such as delayed recovery toward a chosen drill base after consecutive shots. Confirm court calibration and tracking before speaking. Keep unsupported technique claims silent.
- [ ] Play one short cue through earphones during a confirmed break. Support mute from the watch, repeat, cooldown and a silent mode. Cancel queued prompts when play resumes or earphones disconnect. Keep the phone speaker silent unless explicitly enabled.
- [ ] Test the cue path first with scripted events, then on court. Measure cue delay, false prompts, missed contacts, battery use and interruptions. Require zero mid-rally prompts in the scripted tests. Verify that every cue links to the evidence in replay.

### 3. Review, ask the coach and practise again

- [ ] Show a session timeline, rally clips, stroke mix, uncertainty and editable labels. Separate contact count, stroke type and forehand/backhand. Avoid shuttle-speed or impact-quality claims until calibrated against independent measurements.
- [ ] Let the player ask about a specific rally. Ground answers in dated clips, observed metrics and the player's goal. Offer one drill and a measurable target for the next session.
- [ ] Add a curated badminton video library by skill and difficulty. Link a lesson to each drill and compare the next attempt with the player's own baseline.

**Release check** — Finish a real drill, hear a timely cue, open the supporting clip and repeat the drill with a saved comparison. Publish the limitations and measured results.

## Next releases

### 4. Match tracking and progress

- [ ] Add singles and doubles scorecards, manual watch scoring, undo, opponents and game history. Introduce automatic scoring and line-call suggestions only after separate validation, with corrections available.
- [ ] Show weekly, monthly and lifetime trends for rally length, activity, stroke mix and goals. Compare consenting teammates' activity and smash attempts using a watch per player or verified video tracks. Mark uncertain identities.
- [ ] Keep live coaching opt-in for practice. Default match mode to silent tracking.

### 5. Players and community

- [ ] Add opt-in profiles, approximate-area partner discovery, playing level and availability. Add club groups, direct messages, blocking, reporting and privacy controls before public discovery.
- [ ] Add mutually confirmed results, separate singles and doubles ratings, friendly leaderboards and moderated partner feedback. Require explicit sharing for clips. Keep raw watch data private.

## How to prioritize work

Resolve problems that prevent a complete practice session before expanding features. Keep model experiments reproducible, compare against v9 and evaluate on unseen matches. Track the roadmap in GitHub with each tested milestone. Public rankings, social feeds and cosmetic features can wait until the practice experience is useful.
