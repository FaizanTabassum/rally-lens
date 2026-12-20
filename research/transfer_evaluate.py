"""Score the phase-seven update on the unchanged personal recording and reference sets."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from research import court_transfer as transfer, red_flight as flight
from research.far_contacts import inputs
from research.flight import identity
from research.red_evaluate import read, sources, summarize, validate
from research.red_model import save
from research.red_review import compare


def probe(path,hz,cuts):
    """Hide a frame from a continuous, moving track. Return interpolation errors in pixels."""
    eligible=np.flatnonzero(np.convolve(np.isfinite(path).all(axis=1).astype(int),
                                       np.ones(5),mode='same')==5)
    ids=eligible[(eligible%7==3)&(np.linalg.norm(path[eligible+1]-path[eligible-1],axis=1)>4)]
    hidden=path.copy()
    hidden[ids]=np.nan
    recovered=transfer.bridge(hidden,hz,cuts)
    return np.linalg.norm(recovered[ids]-path[ids],axis=1)


def score_gap(errors):
    finite=errors[np.isfinite(errors)]
    correct=int((finite<=5).sum())
    return dict(hidden=len(errors),filled=len(finite),within_5px=correct,
                median_px=float(np.median(finite)) if len(finite) else None)


def check_refs(work):
    for filename in ('reference.sha256','blocks.sha256'):
        for line in (work/filename).read_text().splitlines():
            sha,name=line.split()
            if sha!=hashlib.sha256((work/Path(name).name).read_bytes()).hexdigest():
                raise ValueError('Reference or baseline mismatch')


def assemble(root,movie,base,cfg,names,test):
    data={}
    for name in names:
        work,folder,poses=sources(root,name,test)
        data[name]=transfer.extract(work,folder,cfg,poses,movie,base)
    return data


def assessment(refs,groups,data,base,fit,shared,old):
    scores={}
    for group in groups:
        training={n:r for n,r in refs.items() if n not in group}
        model=flight.train(data,training)
        if set(model['clips'])&set(group):
            raise ValueError('Overlap in personal fit')
        for n in group:
            if n in scores:
                raise ValueError('Repeated evaluation interval')
            events=transfer.infer(data[n],model,base,fit,shared)
            scores[n]=dict(previous=old[n],proposals=compare(events,refs[n]))
    if set(scores)!=set(refs):
        raise ValueError('Missing intervals')
    result=summarize(scores)
    matches=[d for c in scores.values() for d in c['proposals']['details'] if d['event']]
    cue=sum(flight.trajectory(d['event']['flight'])[0]==d['expected'] for d in matches)
    result['trajectory_rule_only']=dict(correct=cue,matched=len(matches))
    return result


def evaluate(movie,root):
    out=root/'phase7'
    prev=root/'phase6'
    fit=root/'phase4/fit'
    check_refs(prev)
    base=read(root/'strokes/current.json')
    config=read(root/'phase3/court.json')
    before=read(prev/'fit/flight.json')
    if identity(movie)!=before['source'] or movie.name!=config['video']:
        raise ValueError('Camera calibration or source mismatch')
    shared=read(out/'fit/shared.json')
    refs=read(prev/'development.json')
    test=read(prev/'test.json')
    old=read(prev/'block-check.json')
    held=read(prev/'evaluation.json')
    spans=before['intervals']
    if set(refs)!=set(spans) or set(refs)&set(test):
        raise ValueError('Unexpected split')
    validate({**spans,**held['intervals']})
    errors=[]
    for n,span in {**spans,**held['intervals']}.items():
        work,folder,_=sources(root,n,n in test)
        cache=work/'red'/(n+'.npz')
        with np.load(cache) as z:
            if z['source'].item()!=identity(movie) or not np.allclose(
                    [z['start'],z['start']+z['seconds']],span,rtol=0,atol=.001):
                raise ValueError('Clip cache changed')
        if n in refs:
            meta,_,path,_,_=inputs(folder,cache)
            with np.load(folder/'scan.npz') as scan:
                errors.append(probe(path,meta['sample_rate'],scan['cuts']))
    gaps=score_gap(np.concatenate(errors))
    print('Hidden sample check',gaps)
    save(out/'gaps.json',gaps)
    data=assemble(root,movie,base,config,refs,False)
    blocks=[[n for n,(s,e) in spans.items() if a<=s and e<=b] for a,b in old['blocks']]
    folds=assessment(refs,blocks,data,base,fit,shared,old['clips'])
    print('Withheld sections',folds['scores'],folds['trajectory_rule_only'])
    save(out/'folds.json',folds)
    individual=assessment(refs,[[n] for n in refs],data,base,fit,shared,
                          {n:c['proposals'] for n,c in read(prev/'folds.json')['clips'].items()})
    save(out/'individual.json',individual)
    print('Individual clips',individual['scores']['proposals'])
    model=flight.train(data,refs)
    model.update(version=7,intervals=spans,source=identity(movie),shared=shared)
    path=out/'fit/personal.json'
    path.write_text(json.dumps(model,separators=(',',':'),allow_nan=False))
    model=read(path)
    test_rows=assemble(root,movie,base,config,test,True)
    logs={}
    for n,r in test.items():
        calls=transfer.infer(test_rows[n],model,base,fit,model['shared'])
        logs[n]=dict(previous=held['clips'][n]['proposals'],proposals=compare(calls,r))
    result=summarize(logs)
    result['model_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    save(out/'evaluation.json',result)
    print('Closing and absent-player test',result['scores']['proposals'])


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('movie',type=Path)
    ap.add_argument('--root',type=Path,default=Path('data'))
    args=ap.parse_args()
    evaluate(args.movie,args.root)
