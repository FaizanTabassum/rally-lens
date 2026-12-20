"""Rebuild and test the local flight profile from the cached, marked recording."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from research import red_flight, red_profile
from research.flight import identity
from research.red_model import save
from research.red_review import aggregate, compare


def read(path):
    return json.loads(path.read_text())


def sources(root,name,test):
    if test:
        work=root/'phase6'
        return work,work/'raw'/name,work/'poses'/(name+'.npz')
    work=root/'phase4'
    folders=(work/'raw',root/'phase3/benchmark',root/'phase3/replay',root/'phase12/replay')
    folder=next(f/name for f in folders if (f/name/'summary.json').is_file())
    poses=next(f/(name+'.npz') for f in (work/'poses',root/'phase3/raw') if (f/(name+'.npz')).is_file())
    return work,folder,poses


def validate(intervals):
    spans=sorted(intervals.values())
    if any(a>=b for a,b in spans) or any(a[1]>b[0] for a,b in zip(spans,spans[1:])):
        raise ValueError('Invalid or overlapping clips')


def summarize(clips):
    summary={}
    for key in ['previous','proposals']:
        counts=aggregate([item[key] for item in clips.values()])
        n,k,m=counts['marked'],counts['correct'],counts['matched']
        counts['family_accuracy']=k/m if m else None
        counts['end_to_end']=k/n if n else None
        summary[key]=counts
    return dict(scores=summary,clips=clips)


def previous_calls(old):
    return [d['event'] for d in old['details'] if d['event']]+old['extra']


def run(movie,root):
    work=root/'phase6'
    old=root/'phase4'
    fit=old/'fit'
    config=read(root/'phase3/court.json')
    base=read(root/'strokes/current.json')
    previous=read(fit/'personal.json')
    old_folds=read(old/'folds.json')['clips']
    if identity(movie)!=previous['source'] or movie.name!=config['video']:
        raise ValueError('Recording does not match calibration')
    for line in (work/'reference.sha256').read_text().splitlines():
        sha,name=line.split()
        if hashlib.sha256((work/Path(name).name).read_bytes()).hexdigest()!=sha:
            raise ValueError('Reference set changed')
    dev=read(work/'development.json')
    test=read(work/'test.json')
    if set(dev)&set(test) or set(dev)!=set(previous['clips']):
        raise ValueError('Unexpected split')
    intervals={}
    paths={}
    for name in [*dev,*test]:
        folder,raw,poses=sources(root,name,name in test)
        paths[name]=(folder,raw,config,poses,movie)
        with np.load(folder/'red'/(name+'.npz')) as z:
            if z['source'].item()!=identity(movie):
                raise ValueError('Mixed recordings')
            start=float(z['start'])
            intervals[name]=(start,start+float(z['seconds']))
    validate(intervals)
    data={n:red_flight.extract(*paths[n]) for n in dev}
    folds={}
    for n,ref in dev.items():
        model=red_flight.train(data,{k:v for k,v in dev.items() if k!=n})
        pred=red_flight.infer(data[n],model,base,fit)
        prev=previous_calls(old_folds[n]['proposals'])
        folds[n]=dict(previous=compare(prev,ref),proposals=compare(pred,ref))
    cross=summarize(folds)
    save(work/'folds.json',cross)
    print('Development',cross['scores'])
    model=red_flight.train(data,dev)
    model.update(intervals={n:intervals[n] for n in dev},source=identity(movie))
    path=work/'fit'/'flight.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(model,separators=(',',':'),allow_nan=False)+'\n')
    model=read(path)
    clips={}
    for n,ref in test.items():
        rows=red_flight.extract(*paths[n])
        pred=red_flight.infer(rows,model,base,fit)
        prev=red_profile.infer(rows,previous,base,fit)
        clips[n]=dict(previous=compare(prev,ref),proposals=compare(pred,ref))
        print(n,'candidates',len(rows),'calls',[(e['t'],e['shot']) for e in pred])
    result=summarize(clips)
    result.update(intervals={n:intervals[n] for n in test},
                  model_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    save(work/'evaluation.json',result)
    print('Unseen clips',result['scores'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('movie',type=Path)
    parser.add_argument('--root',type=Path,default=Path('data'))
    args=parser.parse_args()
    run(args.movie,args.root)
