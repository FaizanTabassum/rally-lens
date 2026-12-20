# Rally Lens

Rally Lens helps badminton players review a match. Import a recording or set a phone behind the court, tap the player to follow, then check the swing timeline and correct the replays. A Wear OS watch can record wrist motion during the same game.

## Get Rally Lens for Android 0.23.0

| Setup | Download |
| --- | --- |
| Phone only, including updates to Preview | [Preview APK](https://raw.githubusercontent.com/FaizanTabassum/rally-lens/main/downloads/0.23.0/RallyLens-0.23-Preview.apk) |
| Phone paired with a Wear OS watch | [Phone APK](https://raw.githubusercontent.com/FaizanTabassum/rally-lens/main/downloads/0.23.0/RallyLens-0.23-Phone.apk) and [Watch APK](https://raw.githubusercontent.com/FaizanTabassum/rally-lens/main/downloads/0.23.0/RallyLens-0.23-Watch.apk) |

These are signed debug builds for testing. Choose one row and update the same app you used previously to keep your local history. If signatures conflict, back up your data before uninstalling. [SHA-256 checksums](https://github.com/FaizanTabassum/rally-lens/blob/main/downloads/0.23.0/SHA256SUMS)

**New in 0.23** — The phone checks for compact serves and stretched returns, and uses foot position to help track players in doubles. In 44 practice excerpts, it matched 51 of 63 contacts, up from 47. Tournament results stayed at 18 of 62. For a second look at a swing, export a request to a Mac with the [video review models](https://github.com/FaizanTabassum/rally-lens/blob/feature/training-loop/android/README.md#video-review-on-a-mac) installed. You decide which suggestions to confirm.

**Import video** on Home lets you choose a saved match. Tap **Open video**, seek to the rally, then tap your player’s number. Or use **Set up match** for the live camera. Analysis runs on the phone. Rally Lens fetches pose detection assets online and keeps the video on your device.

Leave playback on **Auto** for the first run. It starts at half speed and slows down if the phone is skipping too much of each swing. The selected number stays reserved when the tracker loses sight of you. **Searching** means the video is still playing and counting has paused.

Check **Smashes** under **Shot review** for overhead attempts. A jump or fast downswing can also be a clear, drop or missed contact. The app flags these for review. [See the 0.23 test results and limitations](https://github.com/FaizanTabassum/rally-lens/blob/feature/training-loop/android/README.md#023-import-checks).

## Watch the tracker

<p align="center">
  <a href="docs/tracking/rally.webp"><img src="docs/tracking/lift-and-push.gif" width="416" alt="Rally Lens follows the player in red shoes through a lift and a push, tracing the racket wrist in gold."></a>
</p>

Watch the player in red shoes lift the shuttle, then move forward for a push. Mint lines follow the player’s joints. The gold trail follows the racket wrist, and the two gold dots mark possible swings.

<details>
<summary>More replays · Serve and net kill · Doubles recovery</summary>

[![A serve followed by a net kill](docs/tracking/serve.webp)](docs/tracking/serve.webp) | [![The tracker picks up the player again as he moves into an overhead](docs/tracking/overhead.webp)](docs/tracking/overhead.webp)
:---: | :---:
**Serve and net kill** | **Doubles recovery**

</details>

*Half-speed practice footage processed with the Android detector in a desktop simulation. Shot names were added by hand. Faces are blurred and audio is removed.*

**Android 0.23** opens on a dashboard with your latest match. Choose **Matches** for the last seven days of activity or **Coach** for [lift recovery coaching](android/README.md). Use a fixed rear camera, select **Lift recovery** and confirm three lifts from one player selection. Review how your stance changed and where you moved after each lift. The app suggests a six-feed drill to practise the next shot. The focus box also has an optional white shuttle trail.

## Try the apps

**Paired build · Android and Wear OS 0.23**
Start the phone and watch separately. Watch recordings transfer to the phone after play. The app still needs live testing for doubles, wrist timing and shot accuracy.

| Goal | Where to start |
| --- | --- |
| Import a video or use the camera | [Phone setup](android/README.md) |
| Record wrist motion and export a CSV | [Paired phone and watch build](wear/README.md) |
| Track the shuttle, check serves and review stroke suggestions | [Desktop auto-labeling](research/AUTO_LABEL.md) |
| Review automatic rallies, footwork and joint angles | [Desktop session coaching](research/AUTOMATIC_COACH.md) |
| Review video on a laptop | [Training room](trainer/README.md) |
| Label clips with friends | [Team review](team-review/README.md) |
| Train with phone corrections | [Personal training](MOBILE_TRAINING.md) |
| Compare video and pose models | [V-JEPA 2 experiment](research/README.md) |

For your first match, choose **All swings**. Tap the number on the player’s chest once the player is visible. Your number stays selected during a crossing or an exit. Wait for automatic recovery, or use **Change player** to choose again. After **End match**, review each clip before saving or deleting it. Use **Unsure** when you cannot see the shot clearly.

## What happens during a rally?

1. **Track a player.** MediaPipe estimates body positions. Your tap selects one player from up to four visible poses.
2. **Find a possible swing.** Wrist movement triggers a short window around a possible contact. A practice swing can trigger it too.
3. **Estimate the shot.** A small model reads how 12 joints move over roughly one second. It can suggest 12 stroke types or show **Unsure**. If the detector missed the swing, the classifier never sees it.
4. **Review the evidence.** The graph counts movement candidates. The stroke summary includes your corrections. The phone saves reviewed poses for optional laptop training.

## How accurate is it?

The phone uses the same classifier as 0.22. It got 1,215 of 1,775 pre-cut shots right (68.5%) and 19 of 55 usable windows on a separate practice recording. See [model evaluation](MOBILE_TRAINING.md) and [import tests](android/README.md#023-import-checks).

The public baseline classifier for local builds was tested on **1,775 already-cut shots from six players excluded from training and validation**. The test supplied the hitter and the shot window.

| Test setting | Shots classified | Accuracy on those shots |
| --- | ---: | ---: |
| Always predict | 1,775 | 59.9% |
| Accept scores of 0.70 or higher | 957 | 73.6% |

In the second setting, the model left 818 shots undecided. These results measure shot classification. They do not tell us how many swings the camera will catch during a full game.

[Per-shot results and confusion matrix](artifacts/mobile_metrics.json) · [Laptop benchmarks, replay commands and dataset credits](EXPERIMENTS.md) · [Roadmap](ROADMAP.md)

## Contributing

Use separate branches for app, model and data changes. Keep private recordings, reviews, signing keys and downloaded weights out of Git. For the existing development Mac, see [local setup](LOCAL_SETUP.md).

The [first video experiment](research/README.md) compared pose, video and both together on one recording. We need independent matches before changing the phone model.

[Local yellow-shuttle analysis and Android preview](research/FLIGHT.md)
