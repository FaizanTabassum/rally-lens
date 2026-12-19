"""Re-fit the local contact profile leave-one-clip-out, then on all marked clips."""
import argparse
import json
from pathlib import Path

import numpy as np

from research.red_model import classify, dump, predict, samples, save, select, train
from research.red_review import aggregate, compare, original
from research.rally_segments import analyze


def extract(work,folder,config,poses):
    meta=json.loads((folder/'summary.json').read_text())
    turns=analyze(folder,poses,config)['turns']
    previous={e['frame']:e for e in turns}
    rows=samples(folder,work,config)
    with np.load(work/'crops'/(folder.name+'.npz')) as crops, np.load(work/'red'/(folder.name+'.npz')) as z:
        raw=z['raw']
        for r,p in zip(rows,crops['pose'],strict=True):
            k=r['frame']
            e=previous.get(k)
            f=r['features']
            # Relative pose motion and jersey agreement in the native-resolution crop.
            idx=k+2*np.arange(-3,4)
            v=(idx>=0)&(idx<len(raw))
            torso=p[7:14,[11,12,23,24],:2].mean(1)[v]*1.5
            ref=raw[idx[v]]
            errors=np.linalg.norm(torso-ref[:,4:6],axis=1)/ref[:,6]
            ok=errors[np.isfinite(errors)]
            aligned=len(ok)>=2 and np.median(ok)<=.35
            # Multiple stationary shuttle bounces near one foot often look like returns.
            crowded=sum(abs(t['frame']-k)<.6*meta['sample_rate'] for t in turns)>=3
            f.update(linked=float(bool(e and original(e))),
                     partner=float(bool(e and e['group']=='light')),
                     aligned=float(aligned),crowded=float(crowded),
                     measured=float(r['source']=='tracknet'),
                     setup=float(r['release'] and r['source']=='tracknet' and f['compact_release']),
                     wrist_motion=float(f['swing']>.25 and aligned))
    baseline=[{k:e[k] for k in ('t','shot','frame')} for e in turns if original(e)]
    return rows,baseline


def infer(rows,model,base,fit):
    predict(rows,model)
    kept=select(rows,model['threshold'])
    classify(kept,base,fit)
    for r in kept:
        r['review_only']=True
    return [dump(r) for r in kept]


def fold_fit(work):
    root=work.parent
    refs={}
    for file in ['development','held-marks','bonus-marks','audited-marks','rallies-marks']:
        refs.update(json.loads((work/(file+'.json')).read_text()))
    cfg=json.loads((root/'phase3/court.json').read_text())
    base=json.loads((root/'strokes/current.json').read_text())
    rows,previous,intervals={},{},{}
    sources=set()
    for name in refs:
        folder=next(f/name for f in (work/'raw',root/'phase3/benchmark',root/'phase3/replay',
                                      root/'phase12/replay') if (f/name/'summary.json').is_file())
        poses=next(f/(name+'.npz') for f in (work/'poses',root/'phase3/raw') if (f/(name+'.npz')).is_file())
        rows[name],previous[name]=extract(work,folder,cfg,poses)
        with np.load(work/'red'/(name+'.npz')) as z:
            sources.add(z['source'].item())
            intervals[name]=(float(z['start']),float(z['start']+z['seconds']))
    if len(sources)!=1:
        raise ValueError('This profile is for one calibrated recording')
    scores={}
    for name,ref in refs.items():
        start,end=intervals[name]
        other={k:v for k,v in refs.items() if intervals[k][1]<=start or intervals[k][0]>=end}
        if len(other)!=len(refs)-1 or name in other:
            raise ValueError('Overlapping folds')
        model=train(rows,other)
        model['threshold']=.5
        proposals=infer(rows[name],model,base,work/'fit')
        scores[name]=dict(previous=compare(previous[name],ref),proposals=compare(proposals,ref))
    summary={key:aggregate([s[key] for s in scores.values()]) for key in ['previous','proposals']}
    save(work/'folds.json',dict(scores=summary,clips=scores))
    model=train(rows,refs)
    model.update(threshold=.5,intervals=intervals,source=sources.pop())
    save(work/'fit'/'personal.json',model)
    print(model['positives'],model['negatives'],summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    fold_fit(parser.parse_args().work)
