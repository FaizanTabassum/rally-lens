"""Make a small, silent, time-aligned H.264 preview from a completed local scan."""
import argparse
import csv
import json
import subprocess
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from research.flight import identity
from research.rackets import paint
from research.vision_scan import frames


def preview(video, out, ffmpeg='ffmpeg'):
    meta=json.loads((out/'summary.json').read_text())
    events=json.loads((out/'events.json').read_text())
    with np.load(out/'scan.npz',allow_pickle=False) as scan:
        if scan['source'].item()!=identity(video):raise ValueError('Video changed')
        width=int(scan['width'])
        cuts=set(scan['cuts'])
    rate=meta['sample_rate']
    w=round(width*.75)*2
    scale=np.array([w/width,1.5])
    rackets={e['frame']+e['racket']['offset']:e['racket'] for e in events if e['racket']}
    marks={e['frame']:e for e in events}
    pending=out/'preview.pending.mp4'
    command=[ffmpeg,'-nostdin','-loglevel','error','-y','-f','rawvideo','-s',f'{w}x540',
             '-r',str(rate),'-pix_fmt','bgr24','-i','-','-an','-c:v','libx264','-threads','3',
             '-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(pending)]
    trail=deque(maxlen=max(3,round(.20*rate)))
    active=None
    n=0
    with (out/'shuttle.csv').open() as f,subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
        stream=frames(video,meta['start'],meta['seconds'],rate,w,ffmpeg,540)
        try:
            for i,(img,row) in enumerate(zip(stream,csv.DictReader(f),strict=True)):
                n+=1
                img=img.copy()
                if i in cuts:trail.clear();active=None
                if row['status']=='missing':
                    trail.clear()
                else:
                    xy=np.array([float(row['x_px']),float(row['y_px'])])*scale
                    if trail and np.linalg.norm(xy-trail[-1])>165:trail.clear()
                    point=np.rint(xy).astype('int32')
                    trail.append(point)
                    cv2.polylines(img,[np.array(trail)],False,(255,205,88),2,cv2.LINE_AA)
                    color=(80,215,255) if row['status']=='observed' else (165,165,165)
                    cv2.circle(img,tuple(point),10,color,2,cv2.LINE_AA)
                if i in rackets:
                    paint(img,{'points':np.array(rackets[i]['points'])*scale},(243,104,232))
                if i in marks:active=marks[i]
                t=float(row['seconds'])
                cv2.rectangle(img,(0,0),(w,39),(36,30,13),-1)
                def label(text,x,y,color=(240,245,239),size=.59):
                    cv2.putText(img,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
                label('RALLY LENS',14,26,(194,245,125),.66)
                label(f'{int(t//60):02}:{t%60:06.3f}',166,26)
                label('Shuttle  /  '+row['status'],327,26,(80,215,255))
                if i in rackets:label('Racket',w-100,26,(243,150,248))
                if active and i-active['frame']<rate*.75:
                    if i==active['frame']:
                        c=tuple(np.rint(np.array(active['shuttle_xy'])*scale).astype('int32'))
                        cv2.circle(img,c,17,(255,255,255),2,cv2.LINE_AA)
                    title='Check player' if active['identity_warning'] else active['stroke'].capitalize()
                    text=f"REVIEW   /   {active['t']:.2f} s    {title}"
                    cv2.rectangle(img,(10,487),(min(w-10,470),529),(36,30,13),-1)
                    label(text,23,515,(194,245,125),.62)
                proc.stdin.write(img.tobytes())
        finally:
            proc.stdin.close()
            stream.close()
        if proc.wait() or n!=meta['frames']:raise IOError('Incomplete video preview')
    pending.replace(out/'preview.mp4')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('video',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--ffmpeg',default='ffmpeg')
    preview(**vars(cli.parse_args()))
