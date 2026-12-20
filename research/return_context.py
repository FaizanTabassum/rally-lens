"""Use the incoming and outgoing flights to distinguish flat and defensive returns."""
from collections import Counter

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score

from research import match_contacts as mc

TARGETS = ('drive', 'push', 'block')


def gaps(rows, i):
    """Prediction rows use detected gaps. Training rows use marked rally boundaries."""
    event = rows[i]
    if 'rally' not in event:
        prior = None if event['opener'] else rows[i-1]['gap_to_next']
        return prior, event['gap_to_next']
    def distance(j):
        if 0 <= j < len(rows) and event['rally'] == rows[j]['rally']:
            return abs(event['seconds']-rows[j]['seconds'])
    return distance(i-1), distance(i+1)


def vector(d, rows, index, delta=0):
    event = rows[index]
    k = event['frame60'] + delta
    i = k - d['frame'][0]
    prior, after = gaps(rows, index)
    sign = 1 if event['side'] == 'near' else -1
    f, path = d['features'], d['xy']
    stroke = mc.stroke_vector(d, k, event['side'], after)
    x, y = sign*f['dx12'][i], f['dy12'][i]
    a, b = sign*f['vx12'][i], f['vy12'][i]
    u, v = np.hypot(a,b), np.hypot(x,y)
    # Normalize sideways motion to the hitter. Preserve image-space height.
    values = [stroke[1], *stroke[15:], a, b, x, y, v-u, v/(1+u),
              x/(1+v), y/(1+v), a/(1+u), b/(1+u)]
    neighbors = []
    for direction, gap in ((-1, prior), (1, after)):
        n = min(45, round(gap*mc.FPS) if gap else 30)
        ids = i + direction*np.arange(1, n+1)
        p = path[ids[(ids >= 0) & (ids < len(path))]]
        p = p[np.isfinite(p).all(axis=1)]
        if len(p) < 3:
            values.extend([0.]*10)
        else:
            start, end = p[:3].mean(0), p[-3:].mean(0)
            dx, dy = end-start
            high = min(p[:,1])
            values.extend([157-start[1], 157-high, 157-end[1], start[1]-high, end[1]-high,
                           sign*dx, abs(dx), np.hypot(dx,dy)/n, dy, np.mean(p[:,1]<157)])
        # No opposite contact is assumed at the edge of an exchange.
        steps = round((gap or 0)*mc.FPS)
        j = i + direction*steps
        if not steps or not 0 <= j < len(path):
            neighbors.extend([0.]*6)
        else:
            dx = sign*(f['x6'][j]-f['x6'][i])
            dy = f['y6'][j]-f['y6'][i]
            neighbors.extend([157-f['y6'][j], dx, dy, abs(dx)/steps, dy/steps, gap])
    return np.nan_to_num([*values, prior or 0., *neighbors], posinf=0., neginf=0.)


def train(clips, refs, names):
    x, y = [], []
    for n in names:
        for i, row in enumerate(refs[n]):
            family = mc.FAMILIES.get(row['shot'])
            if not family or family == 'serve':
                continue
            for delta in range(-2, 3):
                x.append(vector(clips[n], refs[n], i, delta))
                y.append(family)
    clf = ExtraTreesClassifier(n_estimators=180, min_samples_leaf=4,
                               class_weight='balanced', random_state=13, n_jobs=2)
    return clf.fit(x, y)


def votes(base, context, clip, rows):
    if not np.array_equal(base.classes_, context.classes_):
        raise ValueError('Shot models have inconsistent classes')
    indices = [i for i, e in enumerate(rows) if not e['opener']]
    if not indices:
        return {}
    x = [mc.stroke_vector(clip, r['frame60'], r['side'], r['gap_to_next'])
         for r in (rows[i] for i in indices)]
    y = [vector(clip, rows, i) for i in indices]
    return {rows[i]['frame60']: (p, q) for i,p,q in zip(
            indices, base.predict_proba(x), context.predict_proba(y), strict=True)}


def blend(names, p, q, weight):
    """Limit revisions to decisions involving a flat or defensive return."""
    combined = (1-weight)*p + weight*q
    if names[p.argmax()] in TARGETS or names[combined.argmax()] in TARGETS:
        return combined
    return p


def hints(base, context, clip, rows, weight):
    scores = votes(base, context, clip, rows)
    for r in rows:
        if r['opener']:
            r.update(hint='serve', hint_score=None)
            continue
        p, q = scores[r['frame60']]
        combined = blend(base.classes_, p, q, weight)
        # Keep the established labels in the timeline, even on disagreements.
        r.update(hint=str(base.classes_[p.argmax()]), hint_score=round(float(p.max()),4))
        alternative = str(base.classes_[combined.argmax()])
        if alternative != r['hint']:
            r.update(return_hint=alternative, return_score=round(float(combined.max()),4))


def choose(examples):
    """Score identical contacts across all blends, including false positives per family."""
    truth = [label for label, *_ in examples]
    summary = []
    for weight in (0., .2, .4, .6, .8, 1.):
        guess = [str(names[blend(names, p, q, weight).argmax()]) for _, names, p, q in examples]
        correct = Counter(t for t, g in zip(truth, guess) if t == g)
        summary.append(dict(weight=weight, correct=sum(correct.values()), total=len(truth),
                            targets={k: dict(correct=correct[k], marked=truth.count(k), predicted=guess.count(k))
                                     for k in TARGETS},
                            macro_f1=float(f1_score(truth, guess, labels=list(TARGETS),
                                                    average='macro', zero_division=0))))
    best = max((s for s in summary if s['correct'] >= summary[0]['correct']),
               key=lambda q: (q['macro_f1'], q['correct']))
    return dict(weight=best['weight'], sweep=summary)
