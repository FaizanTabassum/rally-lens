"""Collect synchronized yellow shuttle, motion and optional audio observations."""
import argparse
from pathlib import Path
import subprocess

import cv2
import numpy as np

from research.flight import identity, spots
from research.vision_scan import metadata, frames


def sound(video, count, rate):
    """Transient energy in four bands, relative to the surrounding crowd noise."""
    from scipy.ndimage import median_filter
    stream=subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-i',str(video),'-map','0:a:0?',
                           '-vn','-ac','1','-ar','24000','-f','f32le','-'],
                          stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    a=np.frombuffer(stream.stdout,'f')
    if stream.returncode or len(a)<24000:
        return np.zeros((count,4),'f'),False
    hop=120
    windows=np.lib.stride_tricks.sliding_window_view(a,480)[::hop]
    hann=np.hanning(480).astype('f')
    bands=[]
    for start in range(0,len(windows),4096):
        spec=abs(np.fft.rfft(windows[start:start+4096]*hann))
        bands.append(np.stack([np.log1p(spec[:,i:j].mean(1)*20) for i,j in
                              [(5,24),(24,60),(60,110),(110,200)]],axis=1))
    values=np.vstack(bands)
    excess=values-median_filter(values,(51,1))
    result=np.zeros((count,4),'f')
    idx=np.rint((np.arange(len(values))*hop+240)/24000*rate).astype(int)
    np.maximum.at(result,np.clip(idx,0,count-1),excess)
    return result,True


def yellow(image,old):
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    m=cv2.inRange(hsv,(22,66,148),(46,255,255))
    for c in cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h=cv2.boundingRect(c)
        if not (4<=w*h<=620 and max(w,h)<43):
            continue
        mask=m[y:y+h,x:x+w]
        n=cv2.countNonZero(mask)
        if n<4:continue
        _,s,v,_=cv2.mean(hsv[y:y+h,x:x+w],mask=mask)
        if s<78 or v<160:continue
        change=0 if old is None else cv2.mean(cv2.absdiff(
            old[y:y+h,x:x+w],image[y:y+h,x:x+w]),mask=mask)[1]
        yield (x+w/2)/1.5,(y+h/2)/1.5,w/1.5,h/1.5,s,v,change,n/(w*h)


def collect(movie,output):
    fps,rate,width=metadata(movie)
    if width!=640 or fps!=60 or rate!=30:
        raise ValueError('This match profile uses 60 fps 16:9 footage')
    src=identity(movie)
    if output.exists():
        with np.load(output) as z:
            if z['src'].item()!=src:raise ValueError('Wrong recording')
        return
    points,base,small,old=[],[],[],None
    cv2.setNumThreads(1)
    for k,image in enumerate(frames(movie,0,None,fps,960,height=540)):
        points.extend((k,*r) for r in yellow(image,old))
        if k%2==1:
            base.extend((k//2,*r) for r in spots(cv2.resize(image,(640,360))))
        old=image
        small.append(cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),(80,45),interpolation=cv2.INTER_AREA))
        if k%6000==0:print(k,len(points),flush=True)
    audio,has_audio=sound(movie,len(small),fps)
    if src!=identity(movie):raise ValueError('Source changed')
    output.parent.mkdir(exist_ok=True,parents=True)
    tmp=output.with_suffix('.pending.npz')
    np.savez_compressed(tmp,src=src,yellow=np.array(points,'f').reshape(-1,9),
                        base=np.array(base,'f').reshape(-1,6),gray=np.stack(small),
                        audio=audio,has_audio=has_audio)
    tmp.replace(output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('movie',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    collect(a.movie,a.out)
