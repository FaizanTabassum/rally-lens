# Rally Lens

Rally Lens helps badminton players review a match. Set a phone behind the court, tap the player to follow, then check the swing timeline and correct the replays. A Wear OS watch can record wrist motion during the same game.

**Current build · Android and Wear OS 0.10**
Start the phone and watch separately. Watch recordings transfer to the phone after play. The app still needs live testing for doubles, wrist timing and shot accuracy.

## Try it

| Goal | Where to start |
| --- | --- |
| Use the camera and review highlights | [Phone setup](android/README.md) |
| Record wrist motion and export a CSV | [Paired phone and watch build](wear/README.md) |
| Track the shuttle, check serves and review stroke suggestions | [Desktop auto-labeling](research/AUTO_LABEL.md) |
| Track the shuttle, check serves and review stroke suggestions | [Desktop auto-labeling](research/AUTO_LABEL.md) |
| Review video on a laptop | [Training room](trainer/README.md) |
| Label clips with friends | [Team review](team-review/README.md) |
| Train with phone corrections | [Personal training](MOBILE_TRAINING.md) |
| Compare video and pose models | [V-JEPA 2 experiment](research/README.md) |

For your first match, choose **All swings**. Tap the player’s chest once the camera opens. If players cross and tracking pauses, tap again. After **End match**, review each clip before saving or deleting it. Use **Unsure** when you cannot see the shot clearly.

## What happens during a rally?

1. **Track a player.** MediaPipe estimates body positions. Your tap selects one player from up to four visible poses.
2. **Find a possible swing.** Wrist movement triggers a short window around a possible contact. A practice swing can trigger it too.
3. **Estimate the shot.** A small model reads how 12 joints move over roughly one second. It can suggest 12 stroke types or show **Unsure**. If the detector missed the swing, the classifier never sees it.
4. **Review the evidence.** The graph counts movement candidates. The stroke summary includes your corrections. The phone saves reviewed poses for optional laptop training.

## How accurate is it?

The phone classifier was tested on **1,775 already-cut shots from six players excluded from training and validation**. The test supplied the hitter and the shot window.

| Test setting | Shots classified | Accuracy on those shots |
| --- | ---: | ---: |
| Always predict | 1,775 | 59.9% |
| Accept scores of 0.70 or higher | 957 | 73.6% |

In the second setting, the model left 818 shots undecided. These results measure shot classification. They do not tell us how many swings the camera will catch during a full game.

[Per-shot results and confusion matrix](artifacts/mobile_metrics.json) · [Laptop benchmarks, replay commands and dataset credits](EXPERIMENTS.md) · [Roadmap](ROADMAP.md)

## Contributing

Use separate branches for app, model and data changes. Keep private recordings, reviews, signing keys and downloaded weights out of Git. For the existing development Mac, see [local setup](LOCAL_SETUP.md).

The [first video experiment](research/README.md) compared pose, video and both together on one recording. We need independent matches before changing the phone model.

[Review shuttle flight, train a temporal model and test the Android preview](research/FLIGHT.md)
