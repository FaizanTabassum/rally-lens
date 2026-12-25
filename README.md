# Rally Lens

Rally Lens is an open-source badminton tracker. Follow a player, find possible swings and review short replays to see which shots the player used.

## Get Rally Lens for Android 0.31.0

| Setup | Download |
| --- | --- |
| Phone only, including updates to Preview | [Preview APK](https://raw.githubusercontent.com/FaizanTabassum/rally-lens/main/downloads/0.31.0/RallyLens-0.31-Preview.apk) |
| Phone paired with a Wear OS watch | [Phone APK](https://raw.githubusercontent.com/FaizanTabassum/rally-lens/main/downloads/0.31.0/RallyLens-0.31-Phone.apk) and [Watch APK](https://raw.githubusercontent.com/FaizanTabassum/rally-lens/main/downloads/0.31.0/RallyLens-0.31-Watch.apk) |

These are signed debug builds for testing. Choose one row and update the same app you used previously to keep your local history. If signatures conflict, back up your data before uninstalling. [SHA-256 checksums](https://github.com/FaizanTabassum/rally-lens/blob/main/downloads/0.31.0/SHA256SUMS)

**New in 0.31** — Imported videos now pause after 1.5 seconds without a reliable player match. The video rewinds to the start of the gap or the last counted swing, whichever came later. Your counts stay intact. Tap your player to continue. If they’re off screen, press Play until they return. A new elbow and wrist check can catch some compact returns.

**Import video** on Home opens a saved match. Choose the racket hand, camera angle and shuttle colour. Leave playback on **Auto** and start just before the first serve. Tap the player’s torso. If multiple people are close, tap the correct number to confirm. Use **Change player** if the marker follows someone else.

**Fix a count** with **+ Shot** during playback, or use **Shot timeline → Add missed shot** in the report with the original video time. Choose any of the 12 shot types or **No hit** to remove an extra swing. Timeline edits update the report and history, even when **Save replays** is off. Enable **All swings** to keep silent replays of automatic detections.

Video stays on the device. Automatic tracking needs online pose assets. If loading fails you can still play the video and mark shots manually. Reopen the recording with internet access for automatic analysis. Old reports retain their original detections.

**Import tests** — On 80 familiar excerpts with 125 marks, 0.31 matched 76 contacts within 200 ms at each test rate. At 15 samples per second, 0.30 matched 75 and extra counts fell from 13 to 12. At 30 samples per second, 0.30 matched 73 and extras stayed at 23. These desktop tests used scripted player selections. The tournament recording remains difficult, with only 18 and 20 timing matches out of 62. Timing alone cannot verify the player or stroke.

**12 shot types** — The underlying classifier is unchanged. It got 1,234 of 1,775 labels right on examples with known contact times. On the 125 import marks, 43 shot families matched at the lower rate and 38 at the higher rate, including tentative suggestions and grouping both serves together. Physical phone and watch testing is pending.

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

## What changed on Android

Your player keeps the same number during an exit. The app pauses counting and looks for a confident match when they return. Review swing estimates, confirm shots and open the lift recovery drill from the new dashboard. The examples above show an earlier tracker.

[Import guide](https://github.com/FaizanTabassum/rally-lens/blob/feature/training-loop/android/README.md#import-a-video) · [Earlier tracking tests](https://github.com/FaizanTabassum/rally-lens/blob/feature/training-loop/android/README.md#023-import-checks) · [Android and Wear OS source](https://github.com/FaizanTabassum/rally-lens/tree/feature/training-loop)

## Choose a starting point

| I want to… | Start here |
| --- | --- |
| Analyse a video saved on my phone | [Import a video](https://github.com/FaizanTabassum/rally-lens/blob/feature/training-loop/android/README.md#import-a-video) |
| Track a match with my phone or watch | [Paired app setup](https://github.com/FaizanTabassum/rally-lens/blob/feature/training-loop/wear/README.md) |
| Review an existing video and event list | [Browser review](EXPERIMENTS.md#phone-browser-practice-and-review) |
| Run a trained model on a skeleton clip | [Laptop setup](EXPERIMENTS.md#use-the-trained-models) |
| Label my own footage locally | [Ollama-assisted labelling](EXPERIMENTS.md#one-command-local-setup-and-labeling) |
| Compare video features with skeletons | [V-JEPA 2 experiment](https://github.com/FaizanTabassum/rally-lens/blob/feature/training-loop/research/README.md) |

## What the models do

Imagine two players in a singles match. The software has three separate jobs.

1. **Who hit?** The app follows the player you tap. Laptop replay focuses on the near-side player.
2. **When did they hit?** The replay tool looks for wrist motion and changes in shuttle flight. It proposes moments for review.
3. **What shot was it?** Given one player and a short clip, a classifier estimates the stroke from the movement of their arms, torso and legs.

The public training archive supplies the player and the clip boundaries. It contains skeleton coordinates and labels. Training a video model also requires the corresponding video frames.

## Reading the results

| Laptop benchmark | Accuracy | What the model was given |
| --- | ---: | --- |
| [12 stroke families](artifacts/metrics.json) | 61.6% | A labelled hitter and a pre-cut shot |
| [Three overhead strokes](artifacts/blend.json) | 71.5% | A shot already known to be a smash, clear or drop |

The second task has fewer possible answers. Neither number measures missed swings, false alarms or tracking accuracy in a full match. The [phone model](https://github.com/FaizanTabassum/rally-lens/blob/feature/training-loop/MOBILE_TRAINING.md) has its own evaluation with unseen players.

## What’s next

Test how well a pretrained video encoder distinguishes similar movements, then compare it with pose estimates on the same matches. Watch recordings are currently separate from camera events. Synchronized coaching remains in development.

[Detailed experiments and data credits](EXPERIMENTS.md) · [Product roadmap](ROADMAP.md)
