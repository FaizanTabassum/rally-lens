"""Fit portable movement classifiers from local verified training clips and Smash Hut."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from predict import pose_windows
from research import match_contacts as match, red_flight as flight
from research.court_transfer import bridge, family, geometry, motion
from research.flight import identity
from research.red_evaluate import read
from research.tutorial_fit import prepare


def arm_data(root):
    with np.load(root/'strokes/checked.npz') as z:
        x,y,groups=z['x'],z['y'],set(z['g'])
        if not np.array_equal(z['key'][:,0],z['g']) or len(set(map(tuple,z['key'])))!=len(x):
            raise ValueError('Unverified pose keys')
    for name in ('val','test'):
        with np.load(root/(name+'.npz')) as z:
            if groups.intersection(z['g']):
                raise ValueError('Training and evaluation matches overlap')
    (extra,labels,_),_=prepare(root/'tutorials/XlODCgDRqK0',set(y))
    counts=dict(verified=len(x),matches=len(groups),tutorial=len(extra))
    demo=list(extra)
    target=list(labels)
    for name,marks in read(root/'five/visual.json').items():
        known=set(y)
        for frame,label,confirmed,_ in marks:
            if not confirmed or label not in known:
                continue
            p=np.load(root/'five'/name/f'rgb{frame}.npy')
            visible=p[:,[11,12,23,24],2].min(axis=1)>.4
            if visible.mean()<.8 or not visible[11:14].any():
                continue
            vectors=pose_windows(p,12,25)
            if len(vectors)==1:
                demo.append(vectors[0][:288].reshape(24,12).T)
                target.append(label)
                counts[name]=counts.get(name,0)+1
    return np.concatenate((x,demo)),np.array([family(v) for v in [*y,*target]]),counts


def train_arms(root):
    x,y,counts=arm_data(root)
    a=motion(x)
    scaler=StandardScaler().fit(a)
    clf=LogisticRegression(C=.01,max_iter=350,class_weight='balanced')
    weights=np.where(np.arange(len(y))>=counts['verified'],6.,1.)
    with threadpool_limits(2):
        clf.fit(np.clip(scaler.transform(a),-6,6),y,sample_weight=weights)
    print('Arm training',counts,Counter(y.tolist()),flush=True)
    return dict(counts=counts,labels=clf.classes_.tolist(),coef=clf.coef_.tolist(),
                intercept=clf.intercept_.tolist(),mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist())


def observed_arc(xy,k,hz):
    """Estimate motion from clock times. Leave an unsupported contact untyped."""
    if not 0<=k<len(xy):
        return None
    a=flight.arc(xy,k,hz,1)
    b=flight.arc(xy,k,hz,-1)
    segment=a[(a[:,0]>.03)&(a[:,0]<.19)]
    if len(segment)<3 or len(b)<2 or a[-1,0]<.1:
        return None
    vx,vy=np.median(segment[:,1:]/segment[:,0,None],axis=0)
    speed=np.hypot(vx,vy)
    y=xy[k+round(a[0,0]*hz),1]
    rise=-a[:,2].min()
    values=dict(y=y,apex=y-rise,rise=rise,fall=a[:,2].max(),vx=vx,vy=vy,speed=speed,
                slope=vy/max(1,speed),travel=a[-1,1],duration=a[-1,0],
                arrival=np.linalg.norm(np.ptp(b[:,1:],axis=0)))
    if not np.isfinite(list(values.values())).all():
        return None
    return geometry(values,net=157.)


def smash_data(root,movie):
    hut=root/'phase5'
    obs,scans=match.load(hut,match.DEV)
    sha=hashlib.sha256()
    with movie.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):
            sha.update(chunk)
    if identity(movie)!=obs['src'].item() or sha.hexdigest()!=(hut/'source.sha256').read_text().strip():
        raise ValueError('Smash Hut scan and movie disagree')
    rows=[]
    for name,scan in scans.items():
        d=match.features(scan,obs)
        xy=bridge(d['xy'],60,scan['cuts']*2)
        for r in match.marks(hut,name):
            if not 76<=r['seconds']<420 or r['frame60']>=420*60:
                raise ValueError('Training mark outside development split')
            label={'drop':'drop','clear':'clear',**match.FAMILIES}.get(r['shot'])
            if not label or label=='attack':
                continue
            k=r['frame60']-d['frame'][0]
            values=observed_arc(xy,k,60)
            if values:
                rows.append((dict(features={},flight=values),family(label)))
    return rows


def train_shared(root,movie):
    rows=smash_data(root,movie)
    x,y=zip(*rows)
    print('Smash Hut',len(rows),Counter(y),flush=True)
    return dict(trajectory=flight.forest(x,y,list(x[0]['flight'])),smash_counts=dict(Counter(y)),
                arms=train_arms(root))


if __name__=='__main__':
    result=train_shared(Path('data'),Path('trainingdata/smash-hut-finals-720p.mp4'))
    dest=Path('data/phase7/fit/shared.json')
    dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(json.dumps(result,separators=(',',':'),allow_nan=False))
