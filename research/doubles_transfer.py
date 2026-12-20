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


def exchanges(base, pair_floor):
    """Reject weak isolated pairs and resolve physically implausible fast repeats."""
    groups = []
    for e in base:
        if e['opener']:
            groups.append([])
        groups[-1].append(e)
    result = []
    for group in groups:
        kept = []
        for e in group:
            if (kept and kept[-1]['side'] == e['side']
                    and e['seconds'] - kept[-1]['seconds'] < .5):
                if kept[-1]['score'] >= e['score']:
                    continue
                kept.pop()
            kept.append(e)
        if len(kept) < 2 or (len(kept) == 2 and sum(e['score'] for e in kept) < 2*pair_floor):
            continue
        # Classify from the original flight window. Update only the timeline
        # after pruning so a removed peak cannot extend the classifier input.
        for i, e in enumerate(kept):
            gap = round(kept[i+1]['seconds']-e['seconds'], 4) if i+1 < len(kept) else None
            result.append(dict(e, opener=i == 0, gap_to_next=gap))
    return result


def select_exchanges(candidates, refs):
    """Choose on whole development rallies, retaining the old decoder as a candidate."""
    best = select(candidates, refs)
    truth = sum((refs[n] for n in mc.DEV), [])
    base = [decode(candidates[n], best['cutoff'], best['spacing']) for n in mc.DEV]
    def rank(m):
        return m['with_side'] + m['timing'], m['with_side']
    for pair_floor in (.55, .65, .75):
        pred = sum((exchanges(group, pair_floor) for group in base), [])
        option = dict(best, pair_floor=pair_floor, with_side=mc.score(truth, pred, True)['f1'],
                      timing=mc.score(truth, pred)['f1'])
        if rank(option) > rank(best):
            best = option
    return best


def classify(events, selection, shot, features, returns=None):
    base = decode(events, selection['cutoff'], selection['spacing'])
    if returns is None:
        mc.hints(shot, features, base)
    else:
        from research.return_context import hints
        hints(shot, returns, features, base, selection['return_weight'])
    if 'pair_floor' in selection:
        base = exchanges(base, selection['pair_floor'])
    return base


FOLDS = [('early',), ('tune','extra'), ('learn','gap')]


def fit_returns(root, clips, refs, candidate, selection):
    from research import return_context as context
    examples = []
    for fold in FOLDS:
        names = [n for n in mc.DEV if n not in fold]
        base = mc.train_strokes(root, clips, names)
        model = context.train(clips, refs, names)
        for n in fold:
            raw = decode(candidate[n], selection['cutoff'], selection['spacing'])
            probs = context.votes(base, model, clips[n], raw)
            kept = exchanges(raw, selection['pair_floor']) if 'pair_floor' in selection else raw
            for i, j in mc.score(refs[n], kept, True)['matches']:
                family = mc.FAMILIES.get(refs[n][i]['shot'])
                if family and not kept[j]['opener']:
                    examples.append((family, base.classes_, *probs[kept[j]['frame60']]))
    report = context.choose(examples)
    selection['return_weight'] = report['weight']
    return context.train(clips, refs, mc.DEV), report


def crossfit(clips, extra, refs):
    candidate={}
    for fold in FOLDS:
        models=train([n for n in mc.DEV if n not in fold],clips,extra,refs)
        for n in fold:
            candidate[n]=predictions(models,clips[n],extra[n])
    return candidate


def run(root,dest,*,refine=False,contextual=False):
    obs,scans=mc.load(root,(*mc.DEV,'test'))
    clips={n:mc.features(scans[n],obs) for n in mc.DEV}
    extra={n:add_context(d,scans[n]['cuts']) for n,d in clips.items()}
    refs={n:mc.marks(root,n) for n in mc.DEV}
    candidate=crossfit(clips,extra,refs)
    selection=(select_exchanges if refine else select)(candidate,refs)
    print('Chosen on development',selection,flush=True)
    models=train(mc.DEV,clips,extra,refs)
    shot=mc.train_strokes(root,extra)
    dest.mkdir(exist_ok=True,parents=True)
    profile = dict(models=models, shot=shot, selection=selection, source=obs['src'].item(), clips=mc.DEV)
    if contextual:
        returns, report = fit_returns(root,extra,refs,candidate,selection)
        save(dest/'return-validation.json',report)
        profile.update(returns=returns, returns_review_only=True)
    joblib.dump(profile,dest/'doubles.joblib',compress=3)
    scan=scans['test']
    d=mc.features(scan,obs)
    e=add_context(d,scan['cuts'])
    events=classify(predictions(models,d,e),selection,shot,e,profile.get('returns'))
    truth=mc.marks(root,'test')
    scores=mc.evaluate(truth,events)
    typed=[(mc.FAMILIES[r['shot']],events[j]['hint'],r['side']==events[j]['side'])
           for i,j in scores['matches'] for r in [truth[i]] if r['shot'] in mc.FAMILIES]
    scores['typed']=dict(eligible=sum(r['shot'] in mc.FAMILIES for r in truth),matched=len(typed),
                         correct=sum(a==b for a,b,_ in typed),both=sum(a==b and s for a,b,s in typed))
    if contextual:
        compared = [(truth[i], events[j]) for i,j in scores['matches'] if truth[i]['shot'] in mc.FAMILIES]
        scores['return_trial'] = dict(
            eligible=scores['typed']['eligible'], changed=sum('return_hint' in e for _, e in compared),
            both=sum(r['side']==e['side'] and mc.FAMILIES[r['shot']]==e.get('return_hint',e['hint'])
                     for r,e in compared))
    save(dest/'doubles.json',dict(selection=selection,scores=scores,events=events))
    print('timing',scores['f1'],'with side',scores['with_side']['f1'],
          'far',scores['per_side']['far']['f1'],scores['typed'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('data'))
    args=parser.parse_args()
    run(args.data/'phase5',args.data/'phase7')
