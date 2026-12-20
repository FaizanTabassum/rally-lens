"""Train the phone ensemble on verified badminton windows and reviewed demonstrations."""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from sklearn.metrics import f1_score, log_loss

from predict import stroke_motion
from research.phone_returns import evaluate, read
from research.stroke_fit import parts, score_windows, train, threadpool_limits
from research.tutorial_fit import prepare


def fit(root, out, splits, demos):
    training, validation, _ = splits
    teacher = read(root/'strokes/current.json')
    if teacher['labels'] != np.unique(training[1]).tolist():
        raise ValueError('Incompatible teacher labels')
    if demos:
        extra, _ = prepare(demos, teacher['labels'])
        training = tuple(np.concatenate([a, b]) for a, b in zip(training, extra))
    x, y, _ = training
    print('Training windows', len(y), 'verified', len(splits[0][1]), flush=True)
    soft = softmax(score_windows(teacher, x)/1.6, axis=1)
    for name, seed, jitter, width in [('arms', 271, .54, 112), ('tempo', 272, .88, 96), ('view', 273, .65, 112)]:
        motion = name != 'view'
        samples = [(stroke_motion(x) if motion else x, y, g) for x, y, g in (training, validation)]
        train([*samples, None], out/name, seed=seed, jitter=jitter, epochs=44, width=width,
              camera=not motion, soft_targets=None if name=='tempo' else soft)
        model = read(out/name/'mobile.json')
        if motion:
            model['motion'] = True
        np.testing.assert_allclose(score_windows(model, validation[0]),
                                   np.load(out/name/'validation_logits.npy'), atol=5e-5, rtol=2e-5)
        (out/name/'mobile.json').write_text(json.dumps(model,separators=(',',':'),allow_nan=False))
        print('Exported', name, flush=True)


def select(candidates, validation, counts):
    """Choose up to four networks using validation only, including smash recall."""
    x, y, _ = validation
    labels = np.asarray(candidates['arms']['labels'])
    scores = {}
    for name, model in candidates.items():
        width = 52 if model.get('motion') else 24
        if (model['kind'] != 'tcn' or len(model['mean']) != width or model['labels'] != labels.tolist()):
            raise ValueError('Incompatible member')
        scores[name] = score_windows(model, x)
    best = -1
    for size in range(1, 5):
        for names in combinations(candidates, size):
            if sum(len(candidates[n]['members']) for n in names) > 4:
                continue
            votes = np.mean([scores[n] for n in names], axis=0)
            for power in (0., .1, .2):
                bias = -power*np.log(counts/counts.mean())
                z = votes + bias
                pred = labels[z.argmax(1)]
                f1 = f1_score(y, pred, labels=labels, average=None, zero_division=0)
                attack = f1[labels == 'smash'].item()
                quality = .45*(pred == y).mean() + .40*f1.mean() + .15*attack
                if quality > best:
                    best, chosen = quality, (names, bias, z)
    names, bias, z = chosen
    t = min(np.arange(.8, 1.31, .02), key=lambda a: log_loss(y, softmax(z/a,axis=1), labels=labels))
    model = dict(kind='strokes', labels=labels.tolist(), bias=bias.tolist(), temperature=float(t),
                 models=[candidates[n] for n in names])
    model['version'] = hashlib.sha256(json.dumps(model, sort_keys=True).encode()).hexdigest()[:12]
    np.testing.assert_allclose(score_windows(model, x), z/t, atol=1e-6)
    return model, names


def run(root, out, refit, demos):
    splits = parts(root, root/'strokes/checked.npz')
    if refit:
        fit(root, out, splits, demos)
    baseline = read(root/'phase17/mobile.json')
    candidates = {f'previous-{i}':m for i,m in enumerate(baseline['models'])}
    for name in ('arms','tempo','view'):
        member = read(out/name/'mobile.json')
        np.testing.assert_allclose(score_windows(member, splits[1][0]),
                                   np.load(out/name/'validation_logits.npy'), atol=5e-5, rtol=2e-5)
        candidates[name] = member
    _, counts = np.unique(splits[0][1], return_counts=True)
    model, names = select(candidates, splits[1], counts)
    path = out/'mobile.json'
    path.write_text(json.dumps(model, separators=(',',':'), allow_nan=False))
    print('Selection', names, model['version'], flush=True)
    report = dict(chosen=names, version=model['version'], baseline=baseline['version'],
                  splits=[dict(clips=len(y), matches=np.unique(g).tolist()) for _,y,g in splits])
    for label, split in zip(('validation','test'), splits[1:]):
        report[label] = {}
        for name, m in [('previous',baseline),('candidate',read(path))]:
            r = report[label][name] = evaluate(m, split)
            print(label,name,r['correct'],r['clips'],r['macro_f1'],r['per_class']['smash'],r['selective'],flush=True)
    (out/'mobile_metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data', type=Path, default=Path('data'))
    cli.add_argument('--demos', type=Path)
    cli.add_argument('--fit', action='store_true')
    args = cli.parse_args()
    torch.set_num_threads(3)
    with threadpool_limits(3):
        run(args.data, args.data/'phase27', args.fit, args.demos)
