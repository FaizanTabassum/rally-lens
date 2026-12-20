"""Local far-court tracking for a fixed 16:9 view with one red-shoe navy player."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from research.flight import identity
from research.vision_scan import frames


def feet(image):
    """Locate red footwear in the far half of the 960x540 reference view."""
    roi=image[278:382,390:]
    b,g,r=cv2.split(roi.astype('int16'))
    mask=((r>90)&(r-g>42)&(r-b>40)).astype('uint8')
    n,_,stats,centers=cv2.connectedComponentsWithStats(mask)
    keep=[j for j in range(1,n) if 5<=stats[j,4]<=200 and stats[j,3]<=20]
    if not keep:
        return None
    main=max(keep,key=lambda j:stats[j,4])
    chosen=[j for j in keep if abs(centers[j,0]-centers[main,0])<125 and
            abs(centers[j,1]-centers[main,1])<33 and stats[j,4]>=.13*stats[main,4]]
    pts=centers[chosen]+[390,278]
    return *np.mean(pts,axis=0),np.ptp(pts[:,0]),sum(stats[j,4] for j in chosen)


def observe(image, previous):
    red=feet(image)
    if red is None:
        return np.full(10,np.nan)
    x,y,stance,area=red
    scale=np.clip(.37*(y-335)+35,27,47)
    # Find the jersey above the shoes rather than picking the largest navy blob.
    a=max(0,round(x-2*scale))
    b=round(y-3.25*scale)
    patch=image[b:round(y-1.02*scale),a:round(x+2*scale)]
    blue,g,r=cv2.split(patch.astype('int16'))
    mask=(blue>=38)&(blue-r>=14)&(blue-g>=12)&(r<=82)&(g-r<.35*(blue-r))
    iy,ix=np.where(mask)
    u,v=x,y-2.05*scale
    if len(ix):
        weights=np.exp(-((ix+a-u)**2+(iy+b-v)**2)/(1.55*scale**2))
        u,v=np.average(ix+a,weights=weights),np.average(iy+b,weights=weights)
    density=float(mask.sum()/scale**2)
    motion=0.
    if previous is not None:
        box=np.s_[round(v-1.45*scale):round(v+.85*scale),max(0,round(u-1.45*scale)):round(u+1.45*scale)]
        delta=cv2.absdiff(image[box],previous[box])
        motion=float((delta[:,:,1]>22).mean())
    return np.array([x,y,stance,area,u,v,scale,density,motion,1.],float)


def smooth(raw,hz,cuts):
    """Short interpolation requires evidence of the same jersey on both sides."""
    result=np.full_like(raw,np.nan)
    for idx in np.split(np.arange(len(raw)),np.asarray(cuts,int)):
        valid=idx[np.isfinite(raw[idx,0])]
        if not len(valid):
            continue
        for run in np.split(valid,np.flatnonzero((np.diff(valid)>.48*hz)|
                            (abs(np.diff(raw[valid,0]))>130))+1):
            if len(run)<max(4,.3*hz) or np.count_nonzero(raw[run,7]>.11)<max(3,.17*hz):
                continue
            span=np.arange(run[0],run[-1]+1)
            for j in range(9):
                result[span,j]=np.interp(span,run,raw[run,j])
            result[span,9]=0
            result[run,9]=1
    return result


def collect(video, start, seconds, hz, output):
    if output.exists():
        with np.load(output) as z:
            if (z['source'].item(),float(z['start']),float(z['seconds']),float(z['hz'])) != (
                    identity(video),start,seconds,hz):
                raise ValueError('Incompatible footwear cache')
        return
    output.parent.mkdir(parents=True,exist_ok=True)
    rows=[]
    previous=None
    for img in frames(video,start,seconds,hz,960,height=540):
        rows.append(observe(img,previous))
        previous=img
    if not rows:
        raise ValueError('No video frames')
    tmp=output.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,source=identity(video),start=start,seconds=seconds,hz=hz,raw=np.stack(rows))
    tmp.replace(output)
    print(output.stem,len(rows),int(np.isfinite(np.array(rows)[:,0]).sum()),flush=True)


if __name__=='__main__':
    from research.vision_scan import metadata
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('movie',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('intervals',nargs='+',help='clip/start/seconds')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    _,hz,width=metadata(args.movie)
    if width!=640:
        raise ValueError('This profile expects a 16:9 recording')
    for interval in args.intervals:
        name,t,seconds=interval.split('/')
        collect(args.movie,float(t),float(seconds),hz,args.output/(name+'.npz'))
