"""Shared flight and arm-motion evidence for reviewed contacts on two fixed cameras."""
import numpy as np

from predict import logits, stroke_motion
from research import red_flight as flight
from research.coaching import swing_side
from research.red_model import classify, dump, select
from research.far_contacts import inputs


def bridge(xy,hz,cuts=()):
    """Fill only short, smooth holes. Never bridge a reversal or a camera cut."""
    out=np.array(xy,dtype=float,copy=True)
    ids=np.flatnonzero(np.isfinite(out).all(axis=1))
    cuts=np.asarray(cuts)
    for j in np.flatnonzero((np.diff(ids)>1)&(np.diff(ids)<=round(.10*hz)+1)):
        if j==0 or j+2==len(ids):
            continue
        i,a,b,k=ids[j-1:j+3]
        if a-i>2 or k-b>2 or np.any((i<cuts)&(cuts<=k)):
            continue
        left=(out[a]-out[i])/(a-i)
        right=(out[k]-out[b])/(k-b)
        delta=out[b]-out[a]
        if left@right<=0 or min(left@delta,right@delta)<=0:
            continue
        distance=np.linalg.norm(delta)
        if not 2<distance<=1250*(b-a)/hz:
            continue
        errors=np.linalg.norm(np.stack((left,right))*(b-a)-delta,axis=1)
        if max(errors)>5+.45*distance:
            continue
        out[a+1:b]=out[a]+np.arange(1,b-a)[:,None]*delta/(b-a)
    return out


def family(label):
    if label.endswith('serve'):
        return 'Serve'
    if label in ('net','cross-net'):
        return 'Net Shot'
    return label.title()


def motion(x):
    # Averages in four time bins reduce sensitivity to pose jitter and frame rate.
    a=stroke_motion(x)
    return a.reshape(len(x),4,3,-1).mean(axis=2).reshape(len(x),-1)


def softmax(z):
    p=np.exp(z-z.max(axis=-1,keepdims=True))
    return p/p.sum(axis=-1,keepdims=True)


def arm_vote(x,model):
    feat=np.clip((motion(x)-model['mean'])/model['scale'],-6,6)
    z=feat@np.asarray(model['coef']).T+model['intercept']
    return softmax(z)


def swing(row,poses,base):
    if len(row['vectors'])<2 or not row['features']['aligned'] or row['overlap']:
        return ''
    x=np.stack(row['vectors'])[:,:288].reshape(-1,24,12).transpose(0,2,1)
    model=base['side_model']
    score=softmax(logits(model,x)).mean(axis=0)[model['labels'].index('backhand')]
    visible=[p if np.isfinite(p).all() else None for p in poses]
    return swing_side(visible,10,{'hand':'right'},score)


def extract(work,folder,cfg,poses,movie,base):
    rows=flight.extract(work,folder,cfg,poses,movie)
    meta,track,path,_,picks=inputs(folder,work/'red'/(folder.name+'.npz'))
    hz=meta['sample_rate']
    with np.load(folder/'scan.npz') as z:
        filled=bridge(path,hz,z['cuts'])
    added=np.isfinite(filled[:,0]) & ~np.isfinite(path[:,0])
    with np.load(work/'crops'/(folder.name+'.npz')) as crops:
        for r,p,pick in zip(rows,crops['pose'],picks,strict=True):
            r['swing_side']=swing(r,p,base)
            k=r['frame']
            r['bridged_samples']=int(added[max(0,k-round(.72*hz)):k+round(.72*hz)+1].sum())
            if r['bridged_samples']:
                # Interpolation supports classification only. Never generate a hit from it.
                r['arc_features']=geometry(flight.describe(r,pick,track,filled,hz))
    return rows


def geometry(f,net=160.):
    """Discard left/right camera orientation. Both paths are sampled in a 360p view."""
    return dict(contact=net-f['y'],clearance=net-f['apex'],rise=f['rise'],fall=f['fall'],
                horizontal=abs(f['vx']),vertical=f['vy'],speed=f['speed'],slope=f['slope'],
                travel=abs(f['travel']),duration=f['duration'],arrival=f['arrival'])


def shared_vote(r,model):
    values=r.get('arc_features') or geometry(r['flight'])
    return flight.vote(dict(features={},flight=values),model['trajectory'])


def suggest(row,model,shared):
    f=row['flight']
    local=flight.vote(row,model['family'])
    across=shared_vote(row,shared)
    cue,why=flight.trajectory(f)
    scores={}
    def add(name,v):
        scores[name]=scores.get(name,0.)+v
    for name,p in local.items():
        add(name,.45*p)
    for name,p in across.items():
        add(name,.35*p)
    if len(row['vectors'])>=2:
        x=np.stack(row['vectors'])[:,:288].reshape(-1,24,12).transpose(0,2,1)
        for name,p in zip(shared['arms']['labels'],arm_vote(x,shared['arms']).mean(0),strict=True):
            add(name,.2*float(p))
    for name,p in row['top']:
        add(family(name),.2*p)
    # A class with few training examples can lose every vote in a small fold.
    # Keep the physically supported family competitive if the track is long enough.
    if cue:
        add(cue,.6 if f['duration']>=.2 or cue=='Serve' else .35)
    best=max(scores,key=scores.get)
    if scores[best]<.35:
        return 'Uncertain','weak flight and pose support'
    return best,why if best==cue else 'combined flight and arm motion'


def infer(rows,model,base,fit,shared):
    for row in rows:
        row['score']=flight.contact_score(row,model)
    kept=select(rows,model['threshold'])
    classify(kept,base,fit)
    for r in kept:
        r['shot'],r['basis']=suggest(r,model,shared)
        r['review_only']=True
        if r['shot']=='Serve' and 'serve' in shared:
            from research.serve_depth import depth
            vote=depth(r,shared['serve'])
            if vote is not None:
                r['long_vote']=vote
                r['serve_pose']='long' if vote>=shared['serve']['threshold'] else 'short'
    return [dump(r) for r in kept]
