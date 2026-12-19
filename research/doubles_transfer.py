"""Retrain doubles timing and side on development rallies. Score the withheld interval once."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.signal import find_peaks

from research import match_contacts as mc
from research.court_transfer import bridge
from research.red_model import save


def add_context(d,cuts):
    """Examine longer movement on each side of an apparent reversal, including short gaps."""
    path=bridge(d['xy'],mc.FPS,2*cuts)
    f=dict(d['features'])
    for step in (8,18):
        offsets=np.arange(1,step+1)
        a,u,err_in,n=mc.fit(path,-offsets)
        b,v,err_out,m=mc.fit(path,offsets)
        norm=lambda z:np.linalg.norm(z,axis=1)
        reliable=(n>=3)&(m>=3)
        separation=norm(a-b)
        quality=reliable/(1+err_in+err_out+separation*.2)
        turn=norm(v-u)
        # In this oblique view the near side is to the right. Let the model
        # learn the relationship with the direction of a new shuttle arc.
        for label,values in dict(head_x=u[:,0]-v[:,0],head_y=u[:,1]-v[:,1],
                                 from_x=u[:,0],to_x=v[:,0],into_air=-v[:,1],
                                 entry=n,exit=m,clean=quality,change=quality*turn,
                                 net=(a[:,1]+b[:,1])*.5-157,
                                 support=n+m,spread=separation).items():
            f[f'arc_{step}_{label}']=values
    return dict(d,features=f,xy=path)


def predictions(models,d,enhanced):
    # Both scorers use only their own training clips. Blend before suppressing duplicates.
    x=mc.design(d)
    z=mc.design(enhanced)
    def combined(k):
        return (models[0][k].predict_proba(x)[:,1]+models[1][k].predict_proba(z)[:,1])*.5
    p=combined(0)
    p[~d['ok']]=0.
    side=combined(1)
    return [dict(frame60=int(d['frame'][i]),seconds=round(float(d['frame'][i])/mc.FPS,4),
                 score=round(float(p[i]),5),near_score=round(float(side[i]),5))
            for i in find_peaks(np.r_[0,p,0],distance=15,height=.1)[0]-1]


def decode(events,cutoff,spacing):
    kept=[]
    for event in sorted(events,key=lambda e:-e['score']):
        if event['score']>=cutoff and all(abs(q['frame60']-event['frame60'])>=spacing for q in kept):
            kept.append(event)
    return mc.rallies(sorted(kept,key=lambda e:e['frame60']),cutoff)


def train(names,clips,extra,refs):
    labels=[refs[n] for n in names]
    return [mc.train([source[n] for n in names],labels) for source in (clips,extra)]


def select(candidates,refs):
    truth=sum((refs[n] for n in mc.DEV),[])
    options=[]
    for gap in (15,18,21,24):
        for threshold in (.3,.35,.4,.45,.5,.55):
            pred=sum((decode(candidates[n],threshold,gap) for n in mc.DEV),[])
            correct=mc.score(truth,pred,True)['f1']
            timing=mc.score(truth,pred)['f1']
            options.append(dict(cutoff=threshold,spacing=gap,with_side=correct,timing=timing))
    return max(options,key=lambda m:(m['with_side']+m['timing'],m['with_side'],-m['spacing']))


def run(root,dest):
    obs,scans=mc.load(root,(*mc.DEV,'test'))
    clips={n:mc.features(scans[n],obs) for n in mc.DEV}
    extra={n:add_context(d,scans[n]['cuts']) for n,d in clips.items()}
    refs={n:mc.marks(root,n) for n in mc.DEV}
    candidate={}
    for fold in [('early',),('tune','extra'),('learn','gap')]:
        models=train([n for n in mc.DEV if n not in fold],clips,extra,refs)
        for n in fold:
            candidate[n]=predictions(models,clips[n],extra[n])
    selection=select(candidate,refs)
    print('Chosen on development',selection,flush=True)
    models=train(mc.DEV,clips,extra,refs)
    shot=mc.train_strokes(root,extra)
    dest.mkdir(exist_ok=True,parents=True)
    joblib.dump(dict(models=models,shot=shot,selection=selection,source=obs['src'].item(),
                     clips=mc.DEV),dest/'doubles.joblib',compress=3)
    scan=scans['test']
    d=mc.features(scan,obs)
    e=add_context(d,scan['cuts'])
    events=decode(predictions(models,d,e),selection['cutoff'],selection['spacing'])
    mc.hints(shot,e,events)
    truth=mc.marks(root,'test')
    scores=mc.evaluate(truth,events)
    typed=[(mc.FAMILIES[r['shot']],events[j]['hint'],r['side']==events[j]['side'])
           for i,j in scores['matches'] for r in [truth[i]] if r['shot'] in mc.FAMILIES]
    scores['typed']=dict(eligible=sum(r['shot'] in mc.FAMILIES for r in truth),matched=len(typed),
                         correct=sum(a==b for a,b,_ in typed),both=sum(a==b and s for a,b,s in typed))
    save(dest/'doubles.json',dict(selection=selection,scores=scores,events=events))
    print('timing',scores['f1'],'with side',scores['with_side']['f1'],
          'far',scores['per_side']['far']['f1'],scores['typed'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('data'))
    args=parser.parse_args()
    run(args.data/'phase5',args.data/'phase7')
