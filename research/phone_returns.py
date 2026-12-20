"""Train compact phone models with camera augmentation and soft training labels."""
import argparse
from itertools import combinations
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from scipy.special import softmax
from sklearn.metrics import f1_score, log_loss
from research.stroke_fit import parts, score_windows, train, threadpool_limits
from research.compare_mobile import summarize

FOCUS = ('block', 'drive', 'push', 'drop', 'net shot')
RECIPES = [('tilt', 171, .52, True), ('timing', 172, .88, False), ('view', 173, .76, True)]


def read(path):
    return json.loads(path.read_text())


def fit(root, dest, splits):
    (x, y, _), validation, _ = splits
    teacher = read(root/'strokes/current.json')
    if teacher['labels'] != np.unique(y).tolist():
        raise ValueError('Teacher label order differs from training')
    # Teacher sees only the verified training inputs. Validation uses hard labels.
    soft = softmax(score_windows(teacher, x)/1.6, axis=1)
    print('Teacher', teacher['version'], 'training clips', len(x), flush=True)
    for name, seed, jitter, camera in RECIPES:
        train([splits[0], validation, None], dest/name, seed=seed, jitter=jitter,
              width=96, epochs=44, camera=camera, soft_targets=soft if name!='view' else None)

def select(models, validation, counts):
    """Compare candidates on the same validation clips. Keep a four-network budget."""
    x, y, _ = validation
    labels = np.array(models['preview']['labels'])
    scores = {}
    for name, m in models.items():
        if m['kind'] != 'tcn' or len(m['mean']) != 24 or m['labels'] != labels.tolist():
            raise ValueError('Expected compatible phone networks')
        scores[name] = score_windows(m, x)
    winner, best = None, -1.
    for size in range(1, len(models)+1):
        for names in combinations(models, size):
            if sum(len(models[n]['members']) for n in names) > 4:
                continue
            mean = np.mean([scores[n] for n in names], axis=0)
            for power in (0., .10, .20, .30):
                bias = -power * np.log(counts / counts.mean())
                z = mean+bias
                pred = labels[z.argmax(1)]
                f1 = f1_score(y,pred,labels=labels,average=None,zero_division=0)
                focus = f1[np.isin(labels, FOCUS)].mean()
                quality = (pred==y).mean() + f1.mean() + focus
                if quality > best:
                    best = quality
                    winner = names, bias, z
    names, bias, z = winner
    t = min(np.arange(.8, 1.31, .02), key=lambda a: log_loss(y, softmax(z/a,axis=1), labels=labels))
    model = dict(kind='strokes', labels=labels.tolist(), bias=bias.tolist(), temperature=float(t),
                 models=[models[n] for n in names])
    model['version'] = hashlib.sha256(json.dumps(model, sort_keys=True).encode()).hexdigest()[:12]
    np.testing.assert_allclose(score_windows(model,x),z/t,atol=1e-6)
    return model, names


def evaluate(model, split):
    x, y, _ = split
    labels = np.array(model['labels'])
    scores = score_windows(model,x)
    out = summarize(labels,scores,split)
    top2 = labels[np.argsort(-scores, axis=1, kind='stable')[:,:2]]
    unsure = softmax(scores,axis=1).max(1) < .7
    hit = (top2==y[:,None]).any(axis=1)
    out.update(focus_f1=float(np.mean([out['per_class'][k]['f1-score'] for k in FOCUS])),
               correct=int(np.sum(top2[:,0]==y)), clips=len(y),
               unsure_top_two=int(hit[unsure].sum()), unsure=int(unsure.sum()))
    return out


def run(root, dest, refit=False):
    splits = parts(root,root/'strokes/checked.npz')
    if refit:
        fit(root,dest,splits)
    models = {'preview': read(root/'temporal-mobile/candidate/mobile.json')}
    models.update({n:read(dest/n/'mobile.json') for n,*_ in RECIPES})
    # Reject cached members whose validation output no longer matches this split.
    for name,*_ in RECIPES:
        np.testing.assert_allclose(score_windows(models[name],splits[1][0]),
                                   np.load(dest/name/'validation_logits.npy'),atol=5e-5,rtol=2e-5)
    labels, counts = np.unique(splits[0][1], return_counts=True)
    if models['preview']['labels'] != labels.tolist():
        raise ValueError('Baseline label order differs')
    model, chosen = select(models, splits[1], counts)
    dest.mkdir(exist_ok=True, parents=True)
    path = dest/'mobile.json'
    path.write_text(json.dumps(model,separators=(',',':'),allow_nan=False))
    print('Validation selection', chosen, model['version'], flush=True)
    report = dict(chosen=chosen, version=model['version'], baseline=models['preview']['version'],
                  labels=labels.tolist(), focus=FOCUS, splits=[dict(clips=len(y), matches=np.unique(g).tolist())
                                                          for _,y,g in splits])
    for name, split in zip(('validation','test'), splits[1:]):
        report[name] = {k:evaluate(m, split) for k,m in [('preview',models['preview']),('candidate',read(path))]}
        for k,m in report[name].items():
            print(name,k,m['correct'],m['clips'],m['focus_f1'],m['selective'],m['unsure_top_two'])
    (dest/'mobile_metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data',type=Path,default=Path('data'))
    cli.add_argument('--fit',action='store_true')
    args = cli.parse_args()
    torch.set_num_threads(3)
    with threadpool_limits(3):
        run(args.data,args.data/'phase17',args.fit)
