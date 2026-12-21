# Rally Lens

Rally Lens is an open-source badminton tracker. Follow a player, find possible swings and review short replays to see which shots the player used.

## Get Rally Lens for Android 0.30.0

| Setup | Download |
| --- | --- |
| Phone only, including updates to Preview | [Preview APK](https://raw.githubusercontent.com/FaizanTabassum/rally-lens/main/downloads/0.30.0/RallyLens-0.30-Preview.apk) |
| Phone paired with a Wear OS watch | [Phone APK](https://raw.githubusercontent.com/FaizanTabassum/rally-lens/main/downloads/0.30.0/RallyLens-0.30-Phone.apk) and [Watch APK](https://raw.githubusercontent.com/FaizanTabassum/rally-lens/main/downloads/0.30.0/RallyLens-0.30-Watch.apk) |

These are signed debug builds for testing. Choose one row and update the same app you used previously to keep your local history. If signatures conflict, back up your data before uninstalling. [SHA-256 checksums](https://github.com/FaizanTabassum/rally-lens/blob/main/downloads/0.30.0/SHA256SUMS)

**New in 0.30** — Import video can recover an overhead when a teammate briefly blocks the view. This check needs a descending yellow shuttle, a matching shirt and distinctive red footwear across multiple frames, plus an impact in the recording. It works with replay saving turned off. Other setups keep the usual swing detection. Reimport your recording to use the update.

**Import video** on Home lets you choose a saved match. Tap **Open video**, seek to the rally, then tap your player’s number. Or use **Set up match** for the live camera. Analysis runs on the phone. Rally Lens fetches pose detection assets online and keeps the video on your device.

Leave playback on **Auto** for the first run. It starts at half speed and slows down if the phone is skipping too much of each swing. The selected number stays reserved when the tracker loses sight of you. **Searching** means the video is still playing and counting has paused.

Open **Save clips for → All swings** to review every detected swing. Updates keep your existing filters. Reimport an older recording to use the new analysis. Open **Shot timeline** to check suggestions and correct them in the replays. Turn off **Save replays** for stats only.

**Import tests** — In 80 familiar excerpts with 125 marked contacts, timing matches within 200 ms rose from 71 in 0.29 to 75 in 0.30 at 15 samples per second. Extras stayed at 13. At 30 samples per second, matches rose from 68 to 73 and extras rose from 22 to 23. On the 24 check clips, both versions matched 19 of 39 marks at both rates. A timing match can include a different player or stroke. Distant tournament footage still has frequent misses.

**12 shot types** — On 1,775 separate examples with known contact times, the top prediction was correct 1,234 times (69.5%), up from 1,224 (69.0%). Push, drive and smash recall improved. Cross-net recall stayed at 36%, and block recall fell from 79% to 77%. These are desktop checks. Physical phone and watch testing is pending.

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
