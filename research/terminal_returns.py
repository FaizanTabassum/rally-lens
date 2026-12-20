"""Check difficult returns on the fixed 360p far-court shuttle map."""
import numpy as np

from research import red_flight
from research.far_contacts import nearby


def slow_push(f):
    """Require a measured pause before the next turn and a controlled forward exit."""
    return (0 < f['height'] < 1.5 and .85 <= f['gap'] < 1.7 and f['duration'] >= .35
            and -350 < f['vx'] < -50 and f['speed'] < 350 and f['arrival'] > 50
            and f['travel'] < -35 and f['vy'] < 0)


def terminal(path, k, hz, cuts, *, low):
    """Require a descending flight with a settled tail. No invented points across gaps."""
    if k < 4 or k+round(2*hz) >= len(path) or any(k-4 < c <= k+2*hz for c in cuts):
        return False
    window = path[k:k+round(2*hz)+1]
    ids = np.flatnonzero(np.isfinite(window).all(axis=1))
    if len(ids) < 12 or ids[0] != 0 or ids[1] > .16*hz:
        return False
    visible = window[ids]
    if low and np.min(visible[:,1]) <= 165:
        return False
    # On this camera, a shuttle hit back toward the player's own rear court
    # moves right. A normal return or a second strike breaks this progression.
    down = np.flatnonzero((visible[:,1] >= 225) & (ids > .35*hz))
    if not len(down):
        return False
    stop = down[0]
    flight = visible[:stop+1]
    if (stop < 10 or np.max(np.diff(ids[:stop+1])) > .16*hz
            or flight[-1,0]-flight[0,0] < 60 or np.min(np.diff(flight[:,0])) < -4
            or np.max(np.linalg.norm(np.diff(flight,axis=0),axis=1)/np.diff(ids[:stop+1])) > 30
            or flight[0,1]-flight[:,1].min() < 15 or flight[-1,1]-flight[-5,1] < 15):
        return False
    tail = visible[ids > ids[stop]+.3*hz]
    return bool(len(tail) >= 4 and np.max(np.ptp(tail, axis=0)) < 15
                and np.max(np.linalg.norm(tail-flight[-1], axis=1)) < 35)


def stranded(track, path, hz, cuts):
    """A low reach followed by a brief loss and a flight that never clears the tape."""
    for k in np.flatnonzero((path[:-1,1] > 180) & ~np.isfinite(path[1:,0])):
        k = int(k)
        if (k < 8 or track[k,9] != 1 or not track[k,7] > .11 or not track[k,6] > 0
                or not nearby(track[k], path[k])):
            continue
        approach = path[k-4:k+1,1]
        if (np.isfinite(approach).all() and np.min(np.diff(approach)) > 0
                and approach[-1]-approach[0] > 15 and terminal(path,k,hz,cuts,low=True)):
            yield k


def returns(events, meta, track, path, cuts, check, name):
    hz = meta['sample_rate']
    for e in events:
        f, k = e['flight'], e['frame']
        if (not e['observed'] or e['overlap'] or e['out_of_reach']
                or f['shoe_support'] < .9 or not 2 <= k < len(path)-2
                or any(abs(c-k) <= 2 for c in cuts)):
            continue
        if e['shot'] == 'Drive' and slow_push(f):
            proof = check(k)
            if proof:
                e.update(shot='Push', previous_shot='Drive', racket=proof,
                         return_cue='controlled exit and delayed reply')
        if (e['shot'] == 'Clear' and f['height'] >= 1.5 and f['vx'] > 80 and f['gap'] == 0
                and terminal(path,k,hz,cuts,low=False)):
            # Compare each racket to the shuttle in its own frame during
            # motion blur. Leave the original predicted clock intact.
            evidence = [dict(p, offset_s=round((i-k)/hz,5)) for i in (k-1,k,k+1)
                        if 2 <= i < len(path)-2 and track[i,9] == 1
                        and np.isfinite(path[i]).all() and (p := check(i))]
            proof = max(evidence, key=lambda p:p['score'], default=None)
            if proof and proof['score'] >= .5:
                e.update(shot='Mishit', previous_shot='Clear', racket=proof,
                         return_cue='backward flight ending on the same side')
    for k in stranded(track, path, hz, cuts):
        if any(abs(e['frame']-k) <= .3*hz for e in events):
            continue
        proof = check(k)
        if not proof or proof['score'] < .60 or proof['head_px'] > 8:
            continue
        e = dict(clip=name, frame=k, t=round(meta['start']+k/hz, 5), source='low deflection',
                 shot='Mishit', release=False, observed=True, jump=False, overlap=False,
                 out_of_reach=False, score=proof['score'], score_source='racket', racket=proof,
                 contact_height=float((track[k,5]-1.5*path[k,1])/track[k,6]), context=[0,0,0],
                 return_cue='low reach and terminal flight below tape')
        f = red_flight.describe(e, dict(x=path[k,0], y=path[k,1], incoming=[]), track, path, hz)
        if (np.isfinite(list(f.values())).all() and f['arrival'] > 50 and f['height'] < 0
                and f['shoe_support'] >= .9):
            e['flight'] = {a: round(float(b), 5) for a,b in f.items()}
            events.append(e)
    for event in events:
        if 'return_cue' in event:
            event['basis'] = event['return_cue']
            event['review_only'] = True
