# Rally Lens

Rally Lens is an open-source badminton tracker. Follow a player, find possible swings and review short replays to see which shots the player used.

## Get Rally Lens for Android 0.33.0

| Setup | Download |
| --- | --- |
| Phone only, including updates to Preview | [Preview APK](https://raw.githubusercontent.com/FaizanTabassum/rally-lens/main/downloads/0.33.0/RallyLens-0.33-Preview.apk) |
| Phone paired with a Wear OS watch | [Phone APK](https://raw.githubusercontent.com/FaizanTabassum/rally-lens/main/downloads/0.33.0/RallyLens-0.33-Phone.apk) and [Watch APK](https://raw.githubusercontent.com/FaizanTabassum/rally-lens/main/downloads/0.33.0/RallyLens-0.33-Watch.apk) |

These are signed debug builds for testing. Choose one row and update the same app you used previously to keep your local history. If signatures conflict, back up your data before uninstalling. [SHA-256 checksums](https://github.com/FaizanTabassum/rally-lens/blob/main/downloads/0.33.0/SHA256SUMS)

**New in 0.33** · Offline analysis checks a tighter view when a player with distinctive footwear briefly disappears. It also looks back at the shuttle’s approach to catch short serves, stretched returns and some overheads. A stationary racket hand and still hips help rule out a partner’s swing. The 12-shot classifier and watch recorder are unchanged.

### Import a recording

1. Choose **Import video** and select a local recording. Connect to the internet for the first setup so the phone can install the tracking files. The recording stays on the phone.
2. Choose your camera angle, racket hand and shuttle colour. Enable **Save replays** with **All swings** or select individual shot filters.
3. Leave **Offline** selected, seek to just before the first serve and tap your player. Tap their number if asked. The phone works through the recording at its own pace. Keep the app open. Switching apps pauses analysis. Tap **Resume** to continue.
4. If tracking pauses, tap the player again. If offline decoding stops, tap **Play** to continue in playback mode. The report shows the offline frame count and flags a fallback.
5. Use **+ Shot** during analysis or **Shot timeline → Add missed shot** afterward. Choose **No hit** to remove an extra count. Use **Play** to review a clip, **Keep in Gallery** to export it or **Delete** and confirm to remove it from the app.

### Desktop checks

The same 80 familiar excerpts were used for both versions. A detection matches one marked contact if it falls within 200 ms. A timing match can still belong to the wrong player. The last column counts matches with the correct shot family, including tentative suggestions and grouping both serves together.

| Recording | Marked | Matched | Missed | Extra counts | Correct family |
| --- | ---: | ---: | ---: | ---: | ---: |
| Practice · 0.32 | 63 | 53 | 10 | 7 | 32 |
| Practice · 0.33 | 63 | 57 | 6 | 5 | 34 |
| Tournament · 0.32 | 62 | 20 | 42 | 19 | 5 |
| Tournament · 0.33 | 62 | 20 | 42 | 18 | 5 |

All four additional matches came from practice clips used during development. On the 24 comparison excerpts, the totals stayed the same. Tournament footage remains difficult. These are development tests with scripted player selections, desktop video decoding and the app detector. They do not establish full-match accuracy on a phone. The new shuttle checks use yellow-shuttle footage. White-shuttle tracking still provides a visual trail only.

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

[Import guide](#import-a-recording) · [Earlier tracking tests](https://github.com/FaizanTabassum/rally-lens/blob/feature/training-loop/android/README.md#023-import-checks) · [Earlier Android and Wear OS source](https://github.com/FaizanTabassum/rally-lens/tree/feature/training-loop)

## Choose a starting point

| I want to… | Start here |
| --- | --- |
| Analyse a video saved on my phone | [Import a video](#import-a-recording) |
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
