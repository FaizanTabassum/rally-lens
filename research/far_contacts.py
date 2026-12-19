"""High-resolution far-court crops and additional turns around tracked red shoes."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from research.red_track import smooth
from research.vision_scan import frames
from research.flight import identity


def nearby(foot,xy):
    if not np.isfinite(foot[0]):
        return False
    delta=(xy*1.5-foot[4:6])/foot[6]
    return -3.65<delta[1]<1.8 and abs(delta[0])<3.4 and np.linalg.norm(delta)<3.9


def seeds(track,turns,path,hz):
    """Keep the normal detector. Look for missed reversals and broken approaches."""
    selected=[dict(t) for t in turns if t['frame']<len(track) and
              nearby(track[t['frame']],np.array([t['x'],t['y']]))]
    candidates=[]
    for k in range(6,len(track)-7):
        if not np.isfinite(path[k]).all() or not nearby(track[k],path[k]):
            continue
        a=path[k-6:k+1]
        b=path[k:k+7]
        if not np.isfinite(b[:4]).all():
            continue
        count=next((i for i,q in enumerate(b) if not np.isfinite(q).all()),len(b))
        b=b[:count]
        travel=b[-1]-b[0]
        length=np.linalg.norm(travel)
        if length<30 or length<.82*np.linalg.norm(np.diff(b,axis=0),axis=1).sum():
            continue
        if np.max(np.linalg.norm(np.diff(b,axis=0),axis=1))>65:
            continue
        before=np.flatnonzero(np.isfinite(a[:,0]))
        incoming=a[before]
        approach=path[k]-incoming[0]
        mag=np.linalg.norm(approach)
        if len(before)>=3 and mag>12:
            cos=np.dot(approach,travel)/(length*mag)
            if cos>.35 or np.max(np.linalg.norm(np.diff(incoming,axis=0),axis=1))>95:
                continue
            score=(1-cos)*min(length,mag*2)
        elif travel[1]<-12 and k>=2 and not np.isfinite(path[k-1,0]):
            score=length*.3
        else:
            continue
        candidates.append((score,k,dict(frame=k,x=float(path[k,0]),y=float(path[k,1]),
            source='local arc',incoming=[[int(j+k-6),*a[j]] for j in before],
            outgoing=[[int(k+j),*xy] for j,xy in enumerate(b)])))
    for _,k,candidate in sorted(candidates,reverse=True):
        if all(abs(t['frame']-k)>.24*hz for t in selected):
            selected.append(candidate)
    return sorted(selected,key=lambda t:t['frame'])


def inputs(folder,cache):
    meta=json.loads((folder/'summary.json').read_text())
    with np.load(folder/'scan.npz') as scan,np.load(cache) as z:
        if (scan['source'].item()!=z['source'].item() or abs(meta['start']-z['start'])>.001
                or abs(z['hz']-meta['sample_rate'])>.001 or abs(len(z['raw'])-meta['frames'])>1):
            raise ValueError('Tracking and shuttle caches disagree')
        hz=meta['sample_rate']
        raw=z['raw']
        cuts=scan['cuts']
        track=smooth(raw,hz,cuts)
    path=np.full((len(track),2),np.nan)
    with (folder/'shuttle.csv').open() as f:
        for row in csv.DictReader(f):
            k=int(row['sample'])
            if row['x_px'] and row['status']!='interpolated' and k<len(path):
                path[k]=float(row['x_px']),float(row['y_px'])
    turns=json.loads((folder/'turns.json').read_text())
    picks=seeds(track,turns,path,hz)
    picks=[p for p in picks if not any(abs(int(c)-p['frame'])<.7*hz for c in cuts)]
    return meta,track,path,turns,picks


def locate(image,ref,model,*,world=False):
    """Choose a body inside the far-end crop by shoe and torso agreement."""
    import mediapipe as mp
    x,y=ref[4:6]*2
    scale=ref[6]*2
    size=round(scale*5.8)
    a,b=np.clip(np.rint([x-size/2,y-.45*size]).astype(int),0,[1920-size,1080-size])
    rgb=cv2.cvtColor(image[b:b+size,a:a+size],cv2.COLOR_BGR2RGB)
    result=model.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
    best=None
    for index,raw in enumerate(result.pose_landmarks):
        p=np.array([(q.x*size+a,q.y*size+b,q.visibility) for q in raw],float)
        if p[[11,12,23,24],2].min()<.45:
            continue
        center=p[[11,12,23,24],:2].mean(0)
        feet=p[27:33,:2].mean(0)
        dist=np.linalg.norm(center-[x,y])/scale
        gap=np.linalg.norm(feet-ref[:2]*2)/scale
        cost=dist+.8*gap
        if dist<1.45 and gap<1.4 and (best is None or cost<best[0]):
            p[:,:2]/=3
            best=(cost,p,index)
    if best is None:
        return None
    if world:
        points=result.pose_world_landmarks[best[2]]
        return best[1],np.array([(q.x,q.y,q.z) for q in points],float)
    return best[1]


def cache_pose(movie,folder,red_file,dest,model):
    meta,track,_,_,picks=inputs(folder,red_file)
    keys=np.array([p['frame'] for p in picks],int)
    hz=meta['sample_rate']
    source=identity(movie)
    with np.load(red_file) as r:
        if source!=r['source'].item():
            raise ValueError('Recording has changed')
    if dest.exists():
        with np.load(dest) as z:
            if np.array_equal(z['keys'],keys) and z['source'].item()==source and z['start']==meta['start']:
                return
        raise ValueError('Change destination for different poses')
    wanted={int(k+j*2) for k in keys for j in range(-10,11)}
    blank=np.full((33,3),np.nan,'f')
    result={}
    if wanted:
        for k,image in enumerate(frames(movie,meta['start'],meta['seconds'],hz,1920,height=1080)):
            if k not in wanted or k>=len(track) or not np.isfinite(track[k,0]):
                continue
            p=locate(image,track[k],model)
            if p is not None:
                result[k]=p
    arrays=np.array([[result.get(int(k+j*2),blank) for j in range(-10,11)] for k in keys],'f').reshape(len(keys),21,33,3)
    dest.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(dest,keys=keys,pose=arrays,source=source,start=meta['start'])
    print(folder.name,len(keys),len(result),len(wanted),flush=True)


if __name__=='__main__':
    from research.verify_windows import detector
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('movie',type=Path)
    parser.add_argument('task',type=Path)
    parser.add_argument('work',type=Path)
    parser.add_argument('folders',nargs='+',type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    with detector(args.task) as lm:
        for folder in args.folders:
            cache_pose(args.movie,folder,args.work/'red'/(folder.name+'.npz'),
                       args.work/'crops'/(folder.name+'.npz'),lm)
