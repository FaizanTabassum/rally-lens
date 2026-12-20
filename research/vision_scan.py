"""TrackNet scan of a full movie or a time range. Frame indices are sampled, times are source seconds."""
import argparse
from pathlib import Path
import subprocess
import cv2
import numpy as np
from research.flight import identity, spots
from research.rackets import session

ROOT=Path(__file__).resolve().parents[1]
MODELS=ROOT/'data/vision'


def metadata(video):
    cap=cv2.VideoCapture(str(video))
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        w,h=cap.get(3),cap.get(4)
        if not cap.isOpened() or not 15<=fps<=120 or h<1 or not 1.1<=w/h<=2.2:
            raise ValueError('Use a readable landscape recording at 15–120 fps')
        return fps, min(30.,fps/2 if 45<=fps<=60 else fps), round(w*360/h)
    finally:
        cap.release()


def frames(video,start,seconds,rate,width,ffmpeg='ffmpeg',height=360):
    # A constant presentation clock avoids frame-number drift on phone video.
    args=[ffmpeg,'-nostdin','-loglevel','error','-xerror','-threads','4','-ss',str(start),'-i',str(video)]
    if seconds is not None:args+=['-t',str(seconds)]
    args+=['-map','0:v:0','-an','-vf',f'fps={rate:.9f},scale={width}:{height}:flags=fast_bilinear',
           '-pix_fmt','bgr24','-f','rawvideo','-']
    with subprocess.Popen(args,stdout=subprocess.PIPE,bufsize=2**20) as proc:
        while True:
            data=proc.stdout.read(width*height*3)
            if not data:break
            yield np.frombuffer(data,'u1').reshape(height,width,3)
        if proc.wait():raise IOError('FFmpeg failed while decoding a tracking window')


def peaks(heat):
    """Retain actual peaks and subpixel centres. Low scores remain missing."""
    _,score,_,(x,y)=cv2.minMaxLoc(heat)
    if score<.32:return np.nan,np.nan,score
    l,t=max(0,x-4),max(0,y-4)
    patch=heat[t:y+5,l:x+5]
    m=cv2.moments(np.where(patch>=score*.55,patch,0.))
    return l+m['m10']/m['m00'],t+m['m01']/m['m00'],score


class Tracker:
    def __init__(self, path=MODELS/'tracknet.onnx', threads=4):
        self.net=session(path,threads)
        self.input=self.net.get_inputs()[0].name
        self.batch=np.zeros((1,32,360,640),'f')

    def predict(self,images):
        # One background and eight RGB frames, then five padding channels.
        sample=images[::max(1,len(images)//13)][:15]
        bg=np.median(np.asarray(sample),axis=0)
        self.batch[0,:3]=bg[:,:,::-1].transpose(2,0,1)/255
        results=[]
        for i in range(0,len(images),8):
            clip=images[i:i+8]
            for j in range(8):
                image=clip[min(j,len(clip)-1)]
                np.multiply(image[:, :, ::-1].transpose(2,0,1),1/255,
                            out=self.batch[0,3+3*j:6+3*j],dtype='f')
            maps=self.net.run(None,{self.input:self.batch})[0][0]
            results.extend(peaks(m) for m in maps[:len(clip)])
        return np.array(results,dtype='f')


def scan(video,dest,start=0.,seconds=None,ffmpeg='ffmpeg',tracker=None,yellow=False):
    video=Path(video).resolve(strict=True)
    if start<0 or (seconds is not None and seconds<=0):raise ValueError('Invalid scan range')
    key=identity(video)
    native,rate,width=metadata(video)
    tracker=tracker or Tracker()
    dest=Path(dest)
    dest.parent.mkdir(exist_ok=True,parents=True)
    stamp=f'{key}|{video}|{rate}|{start:.5f}|{seconds}|{yellow}|v1'
    if getattr(tracker, 'cache_tag', None):
        stamp += '|' + tracker.cache_tag
    if dest.exists():
        with np.load(dest,allow_pickle=False) as f:
            if f['stamp'].item()==stamp:return
        raise ValueError('Scan belongs to another video or interval. Choose a new output directory.')
    raw=[]; colours=[]; cuts=[]; prev=None
    clip=[]
    def infer():
        p=tracker.predict(clip)
        p[:,0]*=width/640
        raw.append(p)
        clip.clear()
    for i,frame in enumerate(frames(video,start,seconds,rate,640,ffmpeg)):
        small=cv2.cvtColor(cv2.resize(frame,(80,48)),cv2.COLOR_BGR2GRAY)
        if prev is not None and cv2.mean(cv2.absdiff(prev,small))[0]>25:
            cuts.append(i)
            if clip:infer()
        prev=small
        if yellow:
            colours.extend((i,x*width/640,y,w,h,s) for x,y,w,h,s in spots(frame))
        clip.append(frame)
        if len(clip)==128:infer()
        if (i+1)%1024==0:print(i+1,'frames',flush=True)
    if clip:infer()
    if not raw or identity(video)!=key:raise ValueError('Empty scan or source changed')
    predictions=np.concatenate(raw)
    times=start+np.arange(len(predictions))/rate
    tmp=dest.with_suffix('.pending.npz')
    np.savez_compressed(tmp,stamp=stamp,source=key,times=times,fps=rate,native=native,width=width,
                        peaks=predictions,cuts=np.array(cuts,int),yellow=np.array(colours,'f').reshape(-1,6))
    tmp.replace(dest)
    print(video.name,len(times),'samples',int((predictions[:,2]>=.5).sum()),'strong peaks',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--start',type=float,default=0.)
    parser.add_argument('--seconds',type=float)
    parser.add_argument('--yellow',action='store_true')
    parser.add_argument('--ffmpeg',default='ffmpeg')
    scan(**vars(parser.parse_args()))
