# Can video help distinguish similar strokes?

The phone already uses a pretrained pose tracker. Its badminton classifier learns from joint movement. A video encoder may add clues that joints miss, such as racket position or shuttle flight. It can also learn background shortcuts. This laptop experiment compares both inputs on the same shots.

## What a probe does

We freeze [V-JEPA 2 ViT-L](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) and train only a linear classifier on its output. This keeps the video model unchanged. The probe still needs labelled examples.

1. A reviewer supplies a contact time and a rectangle around the hitter. For continuous footage, start with the **clip_seconds** column from [replay](../EXPERIMENTS.md#stroke-estimates-in-the-replay), then check each proposal.
2. The loader samples 16 distinct RGB frames over one second around contact, pads the crop to a square and resizes it to 256 pixels.
3. The encoder produces video tokens. We average them into 1,024 features and cache the result locally.
4. The trainer fits a class-balanced logistic regression on those features. With poses present it also fits separate heads on joint positions and the concatenated inputs.
5. Training clips determine scaling. Validation macro F1 selects regularization for each head. The test split produces per-class precision, recall, F1 and a confusion matrix.

The classifier has no role in deciding when a point starts, who struck the shuttle or whether a candidate is real. Evaluate those decisions separately on uncut rallies.

## Run it on new matches

Use a separate environment so the optional video dependencies stay out of the Android and lightweight pose builds. Run from the repository root.

```sh
python3 -m venv .venv-video
.venv-video/bin/python -m pip install -r research/requirements.txt
.venv-video/bin/python -m unittest research.test_probe
.venv-video/bin/python -m research.probe --smoke data/match.mp4 --contact 12.5
.venv-video/bin/python -m research.probe data/reviewed.csv
```

The first run downloads roughly 1.3 GB of model weights. To use the existing copy on the development Mac, append `--local data/vjepa2`. CPU is the default. Use `--device mps` or `--device cuda` only when available. See [the encoder API](https://huggingface.co/docs/transformers/model_doc/vjepa2).

Create `data/reviewed.csv` using this format. These example rows illustrate the schema. An actual experiment needs at least two classes represented in every split.

```csv
video,contact_s,match,player,split,stroke,reviewed,x1,y1,x2,y2,pose
a.mp4,12.50,match01,p01,train,smash,true,0.15,0.25,0.90,1,a-1250.npy
b.mp4,31.10,match02,p02,val,drop,true,0.10,0.30,0.85,1,b-3110.npy
c.mp4,22.75,match03,p03,test,smash,true,0.20,0.30,0.95,1,c-2275.npy
```

- Supply authorized, constant-frame-rate video with at least half a second on either side. Use paths relative to the CSV and times relative to the file. The pose archive alone has no RGB frames.
- Use stable match and hitter IDs across files. Keep every cut of a match in one split. The loader rejects shared file paths, match IDs or hitter IDs across splits. Keep opponents in the same split too when constructing the dataset.
- Coordinates are fractions of frame width and height, from top left to bottom right. Include the hitter through the whole swing. Check for camera cuts and other players.
- Use block, clear, cross-net, drive, drop, lift, long serve, net kill, net shot, push, short serve or smash. Only rows marked true are used.
- Leave the pose column blank everywhere for video alone. For a paired comparison, give each clip a finite NumPy array of shape (12, 24). Each of 12 time steps holds hip-centred, body-normalized x/y pairs for both shoulders, elbows, wrists, hips, knees and ankles, left then right.
- Keep the CSV, clips and features under ignored `data/`. Scores and head weights go in `data/probe/`. A new checkpoint or sampling policy needs a fresh output folder.

## Single-match pilot

The supplied professional singles recording has 43 reviewed near-side moments. The labels are hit, no hit, pickup and serve. They cannot distinguish a drop from a smash. We used the first 90 seconds for training, seconds 90–140 for validation and the rest for testing. Windows touching a split boundary are excluded. All clips share the same camera and players.

The paired run requires all 12 sampled poses to be finite. It retained 29 clips, split 15 / 7 / 7. The broad near-court crop is fixed and may include the opponent. Each row below uses a fresh linear classifier. The pose row does not use the Android network.

| Input | Correct out of 7 | Macro F1 |
| --- | ---: | ---: |
| Frozen video features | 5 | 0.604 |
| Joint positions | 6 | 0.881 |
| Both | 6 | 0.881 |

Only one pickup was in this test slice. Video alone misclassified it. One example accounts for the difference, so this cannot establish a winning model.

The separate video-only run included all 43 reviewed moments, split 22 / 10 / 11. It got **7 of 11** test decisions right (macro F1 0.683). It had more training examples and a different test set, so it cannot be compared directly with the table. [Full results and confusion matrices](pilot_metrics.json)

To reproduce locally with the original private trainer database, video and track cache, run `.venv-video/bin/python -m research.pilot --local data/vjepa2`. Keep raw files private. The pilot uses its own four event labels and chronological split. The 12-stroke benchmark above enforces separate matches and hitters.
