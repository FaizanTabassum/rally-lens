"""Choose a compact temporal ensemble on validation, then compare on held-out players."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.metrics import classification_report, confusion_matrix, f1_score, log_loss

from predict import logits
from research.temporal_mobile import dataset, threadpool_limits


def summarize(labels, scores, test):
    _, y, groups = test
    p = softmax(scores, axis=1)
    pred = labels[p.argmax(1)]
    correct = pred == y
    accepted = p.max(1) >= .7
    return dict(accuracy=float(correct.mean()), macro_f1=float(f1_score(y, pred, average='macro')),
                log_loss=float(log_loss(y, p, labels=labels)),
                by_match={str(i): float(correct[groups == i].mean()) for i in np.unique(groups)},
                selective=dict(cutoff=.7, accepted=int(accepted.sum()), coverage=float(accepted.mean()),
                               wrong=int((~correct & accepted).sum()),
                               accuracy=float(correct[accepted].mean()) if accepted.any() else None),
                per_class=classification_report(y, pred, labels=labels, output_dict=True, zero_division=0),
                confusion=confusion_matrix(y, pred, labels=labels).tolist())


def compare(parts, dirs, baseline, out):
    _, (v, y, _), test = parts
    models, validation = [], []
    labels = np.unique(parts[0][1])
    for path in dirs:
        model = json.loads((path/'mobile.json').read_text())
        if model['labels'] != labels.tolist() or any(model[k] != models[0][k] for k in ('mean', 'scale') if models):
            raise ValueError('Incompatible models')
        models.append(model)
        z = logits(model, v)
        np.testing.assert_allclose(z, np.load(path/'validation_logits.npy'), atol=5e-5, rtol=2e-5)
        validation.append(z)
    options = {}
    for size in range(1, len(models)+1):
        for indices in combinations(range(len(models)), size):
            z = np.mean([validation[i] for i in indices], axis=0)
            options[indices] = float(f1_score(y, labels[z.argmax(1)], average='macro'))
    chosen = max(options, key=options.get)
    model = dict(models[0], members=[models[i]['members'][0] for i in chosen])
    del model['version']
    model['version'] = hashlib.sha256(json.dumps(model).encode()).hexdigest()[:12]
    def name(indices):
        return '+'.join(dirs[i].name for i in indices)
    base = json.loads(baseline.read_text())
    if base['labels'] != labels.tolist():
        raise ValueError('Label order mismatch')
    report = dict(version=model['version'], labels=labels.tolist(), selected=name(chosen),
                  split=[dict(clips=len(x), matches=np.unique(g).tolist()) for x, _, g in parts],
                  validation={name(i):dict(macro_f1=s) for i,s in options.items()})
    old, new = [logits(m, test[0]) for m in (base, model)]
    correct = [labels[z.argmax(1)] == test[1] for z in (old, new)]
    report['gained'] = int((correct[1] & ~correct[0]).sum())
    report['lost'] = int((correct[0] & ~correct[1]).sum())
    report['baseline'] = summarize(labels, old, test)
    report.update(summarize(labels, new, test))
    out.mkdir(parents=True, exist_ok=True)
    (out/'mobile.json').write_text(json.dumps(model, separators=(',', ':'), allow_nan=False))
    (out/'mobile_metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report['selected'], report['accuracy'], report['macro_f1'], report['selective'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--extra', type=Path)
    parser.add_argument('--baseline', type=Path, default=Path('artifacts/mobile.json'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('dirs', type=Path, nargs='+')
    args = parser.parse_args()
    with threadpool_limits(2):
        compare(dataset(args.data, args.extra), args.dirs, args.baseline, args.out)
