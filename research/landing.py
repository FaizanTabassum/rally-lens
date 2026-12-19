"""Estimate a first floor contact and withhold unsupported point calls."""
import csv
from functools import lru_cache

import numpy as np

from research import match_contacts as match
from research.court_tracking import transform
from research.red_evaluate import sources


@lru_cache(maxsize=24)
def path_samples(root, clip):
    if clip == 'match':
        obs, scans = match.load(root/'phase5', ['test'])
        d = match.features(scans['test'], obs)
        path = np.column_stack((d['frame']/60, d['xy']*1.5))
        return path[np.isfinite(path).all(axis=1)]
    folder = sources(root, clip, clip == 'closing')[1]
    with (folder/'shuttle.csv').open(newline='') as f:
        return np.array([(float(row['seconds']), float(row['x_px'])*1.5, float(row['y_px'])*1.5)
                         for row in csv.DictReader(f) if row['status']=='observed' and row['x_px']],
                        float).reshape(-1, 3)


def resolve(xy, margin=.45):
    x, y = xy
    if not np.isfinite(xy).all() or not -3 < x < 9.1 or not -3 < y < 16.4:
        return 'unknown', None
    side = 'far' if y < 6.7 else 'near'
    if min(x, 6.1-x) < -margin or min(y, 13.4-y) < -.8:
        return 'outside', side
    if min(x, 6.1-x) < margin or min(y, 13.4-y) < .8:
        return 'line review', side
    if abs(y-6.7) < .7:
        return 'net review', side
    return 'inside', side


def descent(path, i):
    t,x,y = path[i]
    a = path[max(0,i-15):i+1]
    a = a[a[:,0] >= t-.235]
    if len(a)<5 or t-a[0,0] < .105:
        return False
    delta = np.diff(a, axis=0)
    if np.any(delta[:,0] > .085) or np.any(delta[:,0] <= 0):
        return False
    speed = np.linalg.norm(delta[:,1:], axis=1)/delta[:,0]
    return bool(y-a[0,2] >= 23 and y-a[-3,2] >= 3 and
                delta[:,2].min() >= -3 and speed.max() <= 2100 and
                np.linalg.norm(a[-1,1:]-a[0,1:]) >= .86*np.linalg.norm(delta[:,1:],axis=1).sum())


def evidence(path, i, dots, start):
    t,x,y = path[i]
    post = path[(path[:,0] > t) & (path[:,0] <= t+.94)]
    if len(post) < 5:
        return None
    bounce = post[(post[:,0] <= t+.27) & (abs(post[:,1]-x) <= 38)]
    if len(bounce)<2 or bounce[:,2].min() > y-4 or bounce[0,2] > y+3:
        return None
    # Independently verify the moving shuttle against a local bright patch.
    idx = round((t-start)*30)
    bright = dots[(dots[:,5]>=3)&(dots[:,6]>=23)&(dots[:,8]>=158)]
    nearby = bright[(abs(bright[:,0]-idx)<=2)&(np.linalg.norm(bright[:,1:3]-[x,y],axis=1)<12)]
    if not len(nearby):
        return None
    result = dict(time_s=round(float(t),4), image_px=[round(float(x),1),round(float(y),1)],
                  rebound_px=round(float(y-bounce[:,2].min()),1))
    if result['rebound_px'] > 38:
        return None
    # Require a separate stationary tail. A descending flight through a court
    # boundary or a return stroke can also look like a ground contact.
    tail = post[(post[:,0] >= t+.29) & (np.linalg.norm(post[:,1:]-[x,y],axis=1)<45)]
    times = bright[:,0]/30+start-t
    pixels = bright[(times>=.29)&(times<.94)&(np.linalg.norm(bright[:,1:3]-[x,y],axis=1)<32)]
    if len(pixels):
        _, unique = np.unique(pixels[:,0],return_index=True)
        pixels = pixels[unique]
    for source, points in [('track',tail), ('image',pixels)]:
        if len(points)<5:
            continue
        rest = np.median(points[-9:,1:3],axis=0)
        still = points[np.linalg.norm(points[:,1:3]-rest,axis=1)<4.5]
        duration = np.ptp(still[:,0]) if len(still) else 0
        if source=='image':
            duration /= 30
            # Ignore a yellow item that was already present before the approach.
            static = bright[(times<-.18)&(np.linalg.norm(bright[:,1:3]-rest,axis=1)<6)]
            if len(static)>=3 or np.linalg.norm(rest-[x,y])>25:
                continue
        elif np.count_nonzero(np.linalg.norm(post[:,1:]-[x,y],axis=1)>60) > .2*len(post):
            continue
        if len(still)>=5 and duration>=.119 and abs(rest[1]-y)<=16:
            return dict(**result, rest_px=[round(float(q),1) for q in rest], support=source,
                        settled_samples=len(still))
    # Possible bounce, but a player, camera cut or missing tail may hide a return.
    return dict(**result, rest_px=None, support='review', settled_samples=0)


def court_call(point, matrix):
    # A small pixel change at a distant boundary can move the estimate across it.
    offsets = np.array([[0,0],[-4,-4],[4,-4],[-4,4],[4,4]])
    projections = transform(point+offsets, matrix)
    status, side = resolve(projections[0])
    if side and any(resolve(q)!=(status,side) for q in projections[1:]):
        status = 'net review' if abs(projections[0,1]-6.7)<1.4 else 'line review'
    return status, side, projections[0]


def outcome(item, event, path):
    """Suggest the likely winning team only for an evidenced end to active play."""
    if not item or item.get('support') not in ('track','image') or item.get('settled_samples',0)<5:
        return None, 'no settled landing'
    side, bounds = item['side'], item['bounds']
    if side not in ('far','near') or bounds not in ('inside','outside'):
        return None, bounds
    start, end = event['time_s'], item['time_s']
    if not .2 <= end-start <= 2.5 or event['shot'].lower().endswith('serve'):
        return None, 'last exchange uncertain'
    arc = path[(path[:,0]>=start-.035)&(path[:,0]<=end+.005)]
    if (len(arc)<6 or not np.isfinite(arc).all() or arc[0,0]>start+.11
            or arc[-1,0] < end-.05 or np.max(np.diff(arc[:,0]))>.135):
        return None, 'incomplete final flight'
    if np.max(np.linalg.norm(np.diff(arc[:,1:],axis=0),axis=1))>95:
        return None, 'discontinuous final flight'
    opponent = 'near' if side=='far' else 'far'
    if bounds=='inside':
        return opponent, 'shuttle down on '+side+' court'
    dx = np.diff(arc[:,1])
    if (event['side']==side or abs(dx.sum())<125 or
            abs(dx.sum())<.94*np.abs(dx).sum()):
        return None, 'last hitter uncertain'
    return side, 'unreturned shot appears out'


def estimate(r, path, matrix, dots, cuts):
    t0 = r['start']
    t1 = r['end']
    seq = r['events']
    if not seq:
        return None
    last = seq[-1]['time_s']
    times = path[:,0]
    track = path[(times>=max(t0,t1-2.05))&(times<=t1+1.2)]
    review = None
    for i, (t,x,y) in enumerate(track):
        if t < max(t1-1.3,last+.09) or t > t1+.7 or y < 265 or not descent(track,i):
            continue
        if any(last < t0+c/30 <= t+.94 for c in cuts):
            continue
        item = evidence(track,i,dots,t0)
        if not item:
            continue
        status, side, xy = court_call(np.array([x,y]),matrix)
        if not side:
            continue
        if item['support']=='review':
            if review is None:
                review = dict(**item, court_m=None, bounds='unconfirmed', side=None)
            continue
        return dict(**item, court_m=xy.round(2).tolist(), bounds=status, side=side)
    return review
