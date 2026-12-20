# Rally Lens

Rally Lens is an open-source badminton tracker. Follow a player, find possible swings and review short replays to see which shots the player used.

**Looking for the phone or Galaxy Watch app?** The [Android and Wear OS development branch](https://github.com/FaizanTabassum/rally-lens/tree/feature/training-loop) contains the paired apps, replay corrections and wrist recorder. This branch contains the laptop models, browser review tools and local labelling workflow.

## Watch the tracker

[![A serve followed by a net kill](docs/tracking/serve.webp)](docs/tracking/serve.webp) | [![A lift followed by a push](docs/tracking/rally.webp)](docs/tracking/rally.webp) | [![The tracker picks up the player again as he moves into an overhead](docs/tracking/overhead.webp)](docs/tracking/overhead.webp)
:---: | :---: | :---:
**Serve and net kill** | **Lift and push** | **Doubles recovery**

Follow the mint skeleton and the gold trail on the racket wrist. Gold dots on the timeline mark possible swings. In the third clip, watch the player in red shoes move past his partner and jump for the overhead.

These half-speed replays use the Android detector on recorded practice footage in a desktop simulation. The shot names are human annotations. Faces are blurred and audio is removed.

[Android 0.14 setup](https://github.com/FaizanTabassum/rally-lens/blob/feature/training-loop/android/README.md) · [Swing timing results and limitations](https://github.com/FaizanTabassum/rally-lens/blob/feature/training-loop/MOBILE_TRAINING.md#phase-20-doubles-recovery-and-serve-timing)

## Choose a starting point

| I want to… | Start here |
| --- | --- |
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
