"""Phase 17. Compare shot families at fixed doubles detections in two camera views."""
import argparse
import csv
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score

from research import doubles_transfer as dt, match_contacts as mc, visual_doubles as vd
from research.red_model import save
from research.flight import identity
from research.return_context import gaps

FAMILIES = dict(mc.FAMILIES, drop='drop', clear='clear', serve='serve')
TARGETS = ('drive','push','block','drop','net')


def segment(path, k, direction, gap, sign):
    """Follow one side of a stroke, stopping at the next estimated contact."""
    span = round(min(gap or .55, 1.15)*mc.FPS)
    steps = np.arange(1, span+1)
    ids = k + direction*steps
    valid = (ids >= 0) & (ids < len(path))
    steps, ids = steps[valid], ids[valid]
    visible = np.isfinite(path[ids]).all(1)
    pts, steps = path[ids[visible]], steps[visible]
    if len(pts) < 4 or steps[0] > 9:
        return [0.]*13
    a, b = np.median(pts[:3],0), np.median(pts[-3:],0)
    top = np.percentile(pts[:,1], 10)
    dx, dy = b-a
    u, v = a-np.median(pts[3:9],0)
    scale = max(1, steps[-1]-steps[0])
    return [157-a[1], 157-b[1], 157-top, a[1]-top, b[1]-top,
            -sign*dx, dy, np.hypot(dx,dy)/scale, dy/scale, sign*u, v,
            np.mean(pts[:,1]<157), np.std(pts[:,1])]


def features(clip, events, index, offset=0):
    r = events[index]
    k = r['frame60']-clip['frame'][0]+offset
    sign = 1 if r['side']=='near' else -1
    prior, after = gaps(events, index)
    f = clip['features']
    values = [sign, prior or 0., after or 0., (after-prior) if prior and after else 0.]
    for length in (6,12):
        x,y,u,v,a,b = [f[key+str(length)][k] for key in ('x','y','vx','vy','dx','dy')]
        incoming, outgoing = np.hypot(u,v), np.hypot(a,b)
        values.extend([157-y, sign*(x-230), sign*u,v,-sign*a,b,incoming,outgoing,
                       outgoing-incoming, outgoing/(1+incoming), v/(1+incoming), b/(1+outgoing)])
    for direction, gap in [(-1,prior),(1,after)]:
        values.extend(segment(clip['xy'], k, direction, gap, sign))
    return np.nan_to_num(values, nan=0., posinf=0., neginf=0.)


def train(clips, refs, names):
    x,y = [],[]
    for n in names:
        for i,r in enumerate(refs[n]):
            label = FAMILIES.get(r['shot'])
            if not label or label=='serve':
                continue
            for shift in range(-3,4):
                if 0<=r['frame60']-clips[n]['frame'][0]+shift<len(clips[n]['frame']):
                    x.append(features(clips[n],refs[n],i,shift))
                    y.append(label)
    return ExtraTreesClassifier(n_estimators=240, min_samples_leaf=3, random_state=17,
                                n_jobs=2, class_weight='balanced').fit(x,y)


def alternatives(rows, clip, model):
    ids = [i for i,e in enumerate(rows) if not e['opener']]
    if not ids:
        return {}
    votes = model.predict_proba([features(clip, rows, i) for i in ids])
    return {i:(str(model.classes_[p.argmax()]),float(p.max())) for i,p in zip(ids,votes,strict=True)}


def review(rows, clip, model, threshold, *, votes=None):
    if votes is None:
        votes = alternatives(rows,clip,model)
    result = []
    for i,e in enumerate(rows):
        shot,score = votes.get(i,(e['hint'],0.))
        use = score>=threshold and shot!=e['hint']
        result.append(dict(e, trial=shot if use else e['hint'], trial_score=round(score,4) if use else None))
    return result


def metrics(pairs, field):
    truth = [label for label,_ in pairs]
    pred = [r[field] if r else 'miss' for _,r in pairs]
    f1 = f1_score(truth, pred, labels=TARGETS, average='macro', zero_division=0)
    return dict(correct=sum(a==b for a,b in zip(truth,pred)), eligible=len(truth),
                focus_f1=float(f1), focused={k:[sum(a==b==k for a,b in zip(truth,pred)),truth.count(k)]
                                           for k in TARGETS})


def paired(marks, rows):
    ids = dict(mc.score(marks, rows, True)['matches'])
    return [(FAMILIES[r['shot']], rows[ids[i]] if i in ids else None)
            for i,r in enumerate(marks) if r['shot'] in FAMILIES]


def fit(folder, clips, extra, refs):
    proposals = dt.crossfit(clips, extra, refs)
    selection = dt.select_exchanges(proposals, refs)
    options = {t:[] for t in (1.1,.65,.55,.45,.35,.25,0.)}
    for fold in dt.FOLDS:
        names = [n for n in mc.DEV if n not in fold]
        base = mc.train_strokes(folder,extra,names)
        model = train(extra,refs,names)
        for n in fold:
            events = dt.classify(proposals[n],selection,base,extra[n])
            votes = alternatives(events,extra[n],model)
            for t,pool in options.items():
                rows = review(events,extra[n],model,t,votes=votes)
                pool.extend(paired(refs[n],rows))
    scores = {t:metrics(pool,'trial') for t,pool in options.items()}
    first = scores[1.1]
    eligible = [t for t,m in scores.items() if m['correct']>=first['correct']]
    chosen = max(eligible, key=lambda t:(scores[t]['focus_f1'],scores[t]['correct']))
    return dict(threshold=chosen,scores=scores),train(extra,refs,mc.DEV)

def compare(rows, refs, clip, model, threshold):
    events = review(rows, clip, model, threshold)
    pairs = paired(refs, events)
    return dict(review_only=True, primary=metrics(pairs,'hint'), trial=metrics(pairs,'trial'),
                timing_side=mc.score(refs,events,True), events=events)


def run(root):
    folder, dest = root/'phase5', root/'phase17'
    dest.mkdir(exist_ok=True, parents=True)
    obs, scans = mc.load(folder, (*mc.DEV,'test','end'))
    clips = {n:mc.features(scans[n],obs) for n in mc.DEV}
    extra = {n:dt.add_context(d,scans[n]['cuts']) for n,d in clips.items()}
    refs = {n:mc.marks(folder,n) for n in mc.DEV}
    validation, model = fit(folder,clips,extra,refs)
    threshold = validation['threshold']
    save(dest/'court-validation.json',validation)
    joblib.dump(dict(model=model,threshold=threshold,review_only=True),dest/'court.joblib',compress=3)
    profile = joblib.load(root/'phase16/doubles.joblib')
    if profile['source']!=obs['src'].item():
        raise ValueError('Mismatched Smash Hut recording')
    result = {}
    for n in ('test','end'):
        d = mc.features(scans[n],obs)
        x = dt.add_context(d,scans[n]['cuts'])
        rows = dt.classify(dt.predictions(profile['models'],d,x),profile['selection'],profile['shot'],x)
        result[n] = compare(rows,mc.marks(folder,n),x,model,threshold)
    visual = joblib.load(root/'phase16/visual.joblib')
    trial = root/'phase16/transfer'
    for n,marks in [('court','visual'),('followup','followup')]:
        with (trial/(marks+'.csv')).open() as f:
            refs = [dict(r,seconds=float(r['seconds'])) for r in csv.DictReader(f)]
        with np.load(trial/(n+'-review.match10.npz')) as data:
            if (data['source'].item()!=identity(trial/(n+'.mp4'))
                    or not data['stamp'].item().endswith('|'+vd.OneCourt.cache_tag)):
                raise ValueError('Camera or clip changed. Repeat the Phase 16 visual scan.')
            rows = vd.infer(data,visual)
            if n=='court':
                # Same inconclusive reach excluded in the original visual reference.
                rows = [r for r in rows if abs(r['seconds']-10.65)>.15]
            x = dt.add_context(vd.vision(vd.align(data)),data['cuts'])
            result[n] = compare(rows,refs,x,model,threshold)
    save(dest/'court-results.json',result)
    for n,r in result.items():
        print(n,r['primary']['correct'],r['trial']['correct'],r['trial']['eligible'],
              [(q['seconds'],q['hint'],q['trial']) for q in r['events'] if q['trial']!=q['hint']])


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data',type=Path, default=Path('data'))
    run(cli.parse_args().data)
