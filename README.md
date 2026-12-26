# Rally Lens

Rally Lens is an open-source badminton tracker. Follow a player, find possible swings and review short replays to see which shots the player used.

## Get Rally Lens for Android 0.35.0

| Setup | Download |
| --- | --- |
| Phone only, including updates to Preview | [Preview APK](https://raw.githubusercontent.com/FaizanTabassum/rally-lens/main/downloads/0.35.0/RallyLens-0.35-Preview.apk) |
| Phone paired with a Wear OS watch | [Phone APK](https://raw.githubusercontent.com/FaizanTabassum/rally-lens/main/downloads/0.35.0/RallyLens-0.35-Phone.apk) and [Watch APK](https://raw.githubusercontent.com/FaizanTabassum/rally-lens/main/downloads/0.35.0/RallyLens-0.35-Watch.apk) |

These are signed debug builds for testing. Choose one row and update the same app you used previously to keep your local history. If signatures conflict, back up your data before uninstalling. [SHA-256 checksums](https://github.com/FaizanTabassum/rally-lens/blob/main/downloads/0.35.0/SHA256SUMS)

**New in 0.35** · Offline imports follow a yellow shuttle through brief gaps in player tracking. The app checks the player’s hand position before counting a serve. It also checks whether a shuttle flew past the racket or a nearby partner was more likely to have hit it. The 12-shot classifier, replay controls and watch recorder are unchanged.

### Import a recording

1. Choose **Import video** and select a local recording. Connect to the internet for the first setup so the phone can install the tracking files. The recording stays on the phone.
2. Choose your camera angle, racket hand and shuttle colour. Enable **Save replays** with **All swings** or select individual shot filters.
3. Leave **Offline** selected, seek to just before the first serve and tap your player. Tap their number if asked. The phone works through the recording at its own pace. Keep the app open. Switching apps pauses analysis. Tap **Resume** to continue.
4. If tracking pauses, tap the player again. If offline decoding stops, tap **Play** to continue in playback mode. The report shows the offline frame count and flags a fallback.
5. Use **+ Shot** during analysis or **Shot timeline → Add missed shot** afterward. Choose **No hit** to remove an extra count. Use **Play** to review a clip, **Keep in Gallery** to export it or **Delete** and confirm to remove it from the app.

### Desktop checks

Both versions processed the same 80 excerpts with scripted player selections. Each marked contact can match one detection within 200 ms. A timing match can still belong to the wrong player. The last column counts matches with the correct shot family, including **possible** suggestions and grouping both serves together.

| Recording | Marked | Matched | Missed | Extras | Correct family |
| --- | ---: | ---: | ---: | ---: | ---: |
| Practice · 0.34 | 63 | 57 | 6 | 5 | 40 |
| Practice · 0.35 | 63 | 59 | 4 | 3 | 42 |
| Tournament · 0.34 | 62 | 20 | 42 | 18 | 5 |
| Tournament · 0.35 | 62 | 21 | 41 | 17 | 5 |

The app recovered two practice serves and one tournament return. It removed three extra counts and kept every previously matched contact. All gains came from development excerpts. Totals on the 24 comparison excerpts stayed the same. Tournament footage remains difficult.

Both versions also produced the same four detections across three additional practice segments totalling 79 seconds. They caught an overhead during a doubles crossing. They also counted a shuttle pickup and a return between points. Use **No hit** to remove these from the report.

**Classifier only** · Given the hitter and 1,775 pre-cut shots from players outside training, the first choice was right 1,243 times (70.0%). At a score of 0.70 or higher, 795 of 950 accepted choices were right (83.7%). Cross-net shots, drives and pushes remain difficult.

These tests used desktop decoding and simulated phone controls. Full matches and on-device performance still need testing. White-shuttle tracking provides a visual trail only.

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

The second task has fewer possible answers. Neither number measures missed swings, false alarms or tracking accuracy in a full match. See the [Android 0.35 checks](#desktop-checks) for the phone results.

## What’s next

Separate play from shuttle pickups and returns between points. Check hitter identity, misses and extra counts on new full rallies. Watch recordings are currently separate from camera events. Synchronized coaching remains in development.

[Detailed experiments and data credits](EXPERIMENTS.md) · [Product roadmap](ROADMAP.md)
