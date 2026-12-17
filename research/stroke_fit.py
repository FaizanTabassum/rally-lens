"""Cross-check ShuttleSet annotations, fit on training matches and score unseen players."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
import torch

from predict import features, stroke_motion, logits
from research.compare_mobile import summarize
from research.temporal_mobile import dataset, train, threadpool_limits
from train import FAMILY, annotations


def verified(root, dest):
    """Reconstruct only training rows. Check the clip key against the annotation table."""
    (cached, labels, groups), validation, test = dataset(root)
    accepted = set(groups)
    if not accepted.isdisjoint(np.r_[validation[2],test[2]]):
        raise ValueError('Training and evaluation groups overlap')
    table = annotations(root/'labels.zip')
    samples, rejected, keys = [], Counter(), set()
    for path in sorted((root/'dataset_npy/train').glob('*/*_joints.npy')):
        side, _, kind = path.parent.name.partition('_')
        key = tuple(map(int,path.stem.split('_')[:4]))
        if key[0] not in accepted or kind not in FAMILY:
            continue
        record = table.get(key)
        if not record or record[0] != FAMILY[kind]:
            rejected['missing or conflicting annotation'] += 1
            continue
        if key in keys:
            raise ValueError(f'Duplicate clip key {key}')
        skeleton = np.load(path,allow_pickle=False)[:,{'Top':0,'Bottom':1}[side]]
        try:
            vector = features(skeleton)[:288].reshape(24,12).T.copy()
        except ValueError:
            rejected['low pose coverage'] += 1
            continue
        keys.add(key)
        samples.append((vector,record[0],key[0],key))
    x,y,g,k = [np.asarray(v) for v in zip(*samples)]
    if not np.array_equal(np.unique(y),np.unique(labels)) or len(x)>len(cached):
        raise ValueError('Unexpected label coverage')
    dest.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(dest,x=x,y=y,g=g,key=k)
    print(len(x),dict(rejected),Counter(y.tolist()),flush=True)


def parts(root, archive):
    training, validation, test = dataset(root)
    with np.load(archive,allow_pickle=False) as d:
        x,y,g = d['x'],d['y'],d['g']
        keys = d['key']
    if keys.shape!=(len(y),4) or not np.array_equal(keys[:,0],g) or len(set(map(tuple,keys)))!=len(g):
        raise ValueError('Duplicate or inconsistent training keys')
    if not set(g).issubset(training[2]) or not set(g).isdisjoint(np.r_[validation[2],test[2]]):
        raise ValueError('Training and evaluation groups overlap')
    if not np.array_equal(np.unique(y),np.unique(training[1])):
        raise ValueError('Missing or unknown stroke family')
    if x.shape!=(len(y),12,24) or not np.isfinite(x).all():
        raise ValueError('Invalid poses')
    return [(x,y,g),validation,test]


RECIPES = [('pose',163,.68,128), ('arms',71,.42,96), ('late',121,.9,96), ('swing',203,.72,128)]
FOCUS = ('drop','drive','net shot','smash')


def score_windows(model, x):
    return np.concatenate([logits(model,x[i:i+256]) for i in range(0,len(x),256)])


def choose(labels, y, counts, validation):
    """Select on validation only. Use modest prior correction for rare strokes."""
    targets = np.isin(labels, FOCUS)
    chosen = None
    best = -1
    for size in range(1,len(validation)+1):
        for indices in combinations(range(len(validation)), size):
            mean = np.mean([validation[i] for i in indices], axis=0)
            for power in (0., .15, .30, .45):
                bias = -power * np.log(counts / counts.mean())
                pred = labels[(mean + bias).argmax(1)]
                f1 = f1_score(y, pred, labels=labels, average=None, zero_division=0)
                scores = dict(accuracy=float(np.mean(pred==y)), macro_f1=float(f1.mean()),
                              focus_f1=float(f1[targets].mean()))
                quality = scores['accuracy'] + scores['macro_f1'] + scores['focus_f1']
                if quality > best:
                    best = quality
                    chosen = indices,bias,dict(scores, prior_power=power)
    return chosen


def evaluate(splits, out, baseline):
    (x,y,_), (v,vy,_), test = splits
    labels,counts = np.unique(y, return_counts=True)
    base = json.loads(baseline.read_text())
    if base['labels'] != labels.tolist():
        raise ValueError('Baseline labels do not match')
    members,validation = [],[]
    for name,*_ in RECIPES:
        folder = out/name
        model = json.loads((folder/'mobile.json').read_text())
        if model['labels'] != labels.tolist():
            raise ValueError('Member labels do not match')
        model['motion'] = name in ('arms','swing')
        z = score_windows(model,v)
        np.testing.assert_allclose(z, np.load(folder/'validation_logits.npy'), atol=5e-5, rtol=2e-5)
        members.append(model)
        validation.append(z)
    indices,bias,scores = choose(labels,vy,counts,validation)
    model = dict(kind='strokes',labels=labels.tolist(),bias=bias.tolist(),
                 models=[members[i] for i in indices])
    dump = json.dumps(model,separators=(',',':'),allow_nan=False)
    model['version'] = hashlib.sha256(dump.encode()).hexdigest()[:12]
    candidate = out/'candidate'
    candidate.mkdir(parents=True,exist_ok=True)
    dest = candidate/'strokes.json'
    dest.write_text(json.dumps(model,separators=(',',':'),allow_nan=False))
    exported = json.loads(dest.read_text())
    expected = np.mean([validation[i] for i in indices],axis=0) + bias
    np.testing.assert_allclose(score_windows(exported,v),expected,atol=1e-6)
    report = dict(version=model['version'],baseline_version=base['version'],labels=labels.tolist(),
                  selected=[RECIPES[i][0] for i in indices],validation=scores,
                  split=[dict(clips=len(a),matches=np.unique(g).tolist()) for a,_,g in splits])
    print(report,flush=True)
    for name,weights in [('baseline',base),('candidate',exported)]:
        metrics = summarize(labels,score_windows(weights,test[0]),test)
        metrics['focus_f1'] = float(np.mean([metrics['per_class'][k]['f1-score'] for k in FOCUS]))
        report[name] = metrics
        print(name, metrics['accuracy'], metrics['macro_f1'], metrics['focus_f1'], metrics['selective'])
        for k in FOCUS:
            print(k,metrics['per_class'][k])
    (candidate/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('data'))
    parser.add_argument('--out',type=Path,default=Path('data/strokes'))
    parser.add_argument('--baseline',type=Path,help='Model used for the held-out comparison')
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--fit',action='store_true')
    parser.add_argument('--evaluate',action='store_true')
    args=parser.parse_args()
    archive=args.out/'checked.npz'
    if args.prepare:verified(args.data,archive)
    if args.fit:
        torch.set_num_threads(3)
        with threadpool_limits(3):
            splits=parts(args.data,archive)
            for name,seed,jitter,width in RECIPES:
                inputs=splits
                if name in ('arms','swing'):
                    inputs=[(stroke_motion(x),y,g) for x,y,g in splits[:2]]+[splits[2]]
                train(inputs,args.out/name,seed=seed,jitter=jitter,width=width,epochs=48)
    if args.evaluate:
        with threadpool_limits(2):
            prior=args.data/'temporal-mobile/candidate/mobile.json'
            baseline=args.baseline or (prior if prior.is_file() else Path('artifacts/mobile.json'))
            evaluate(parts(args.data,archive),args.out,baseline)
