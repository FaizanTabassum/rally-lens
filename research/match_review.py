"""Export local evidence and a subtitled replay for a fixed-camera match."""
import argparse
import csv
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from research.flight import identity
from research.court_transfer import bridge
from research.match_contacts import DEV, FPS, features, load, marks, subset
from research.rackets import Rackets


def validate(movie,obs):
    if identity(movie)!=obs['src'].item():
        raise ValueError('Movie and observations differ')


def evidence(movie,root):
    """Measure racket proximity for review only, without modifying the scores."""
    pred=json.loads((root/'predictions.json').read_text())
    obs,scans=load(root,pred)
    validate(movie,obs)
    wanted={}
    for name,rows in pred.items():
        d=features(scans[name],obs)
        for row in rows:
            k=row['frame60']
            for delta in [-2,0,2]:
                i=k+delta-d['frame'][0]
                if not 0<=i<len(d['xy']):continue
                point=d['xy'][i]
                if np.isfinite(point).all():
                    wanted[k+delta]=(row,point)
    rackets=Rackets('data/vision')
    cap=cv2.VideoCapture(str(movie))
    try:
        for k in range(max(wanted,default=-1)+1):
            if not cap.grab():raise IOError('Source ended early')
            if k not in wanted:continue
            ok,image=cap.retrieve()
            if not ok:raise IOError('Cannot read frame')
            row,point=wanted[k]
            for racket in rackets.detect(image,.23):
                head=racket['head']*360/image.shape[0]
                radius=float(racket['radius'])*360/image.shape[0]
                ratio=float(np.linalg.norm(head-point))/radius
                if ratio<row.get('distance_radii',float('inf')):
                    row.update(distance_radii=round(ratio,2),evidence_frame=k,
                               head_x=round(float(head[0]),1),head_y=round(float(head[1]),1),
                               racket_score=round(float(racket['score']),3))
            if k%100==0:print('frame',k,flush=True)
    finally:
        cap.release()
    table=[]
    for key in sorted(pred,key=lambda k:scans[k]['times'][0]):
        for row in pred[key]:
            table.append(dict(segment=key,split='development' if key in DEV else
                              ('test' if key=='test' else 'unscored'),**row))
    cols=list(dict.fromkeys(k for row in table for k in row))
    with (root/'all-contacts.csv').open('w') as f:
        w=csv.DictWriter(f,cols)
        w.writeheader()
        w.writerows(table)
    print(len(table),'proposals,',sum(r.get('distance_radii',100)<2 for r in table),
          'with a racket head within two radii')


def comparison(root):
    report=json.loads((root/'scores.json').read_text())
    events=json.loads((root/'predictions.json').read_text())['test']
    ref=marks(root,'test')
    matched=dict(report['test']['fusion']['matches'])
    rows=[]
    for i,r in enumerate(ref):
        p=events[matched[i]] if i in matched else None
        status='miss' if not p else ('correct side' if p['side']==r['side'] else 'wrong side')
        rows.append(dict(frame60=r['frame60'],seconds=r['seconds'],rally=r['rally'],status=status,
                         basis=r['basis'],marked_side=r['side'],shirt=r['shirt'],marked_shot=r['shot'],
                         predicted_time=p['seconds'] if p else None,predicted_side=p['side'] if p else '',
                         predicted_hint=p['hint'] if p else '',
                         delta_ms=round((p['seconds']-r['seconds'])*1000) if p else None))
    for i,p in enumerate(events):
        if i not in matched.values():
            rows.append(dict(frame60=p['frame60'],seconds=p['seconds'],rally='',status='extra',
                             basis='',marked_side='',shirt='',marked_shot='',predicted_time=p['seconds'],
                             predicted_side=p['side'],predicted_hint=p['hint'],delta_ms=None))
    rows.sort(key=lambda r:r['seconds'])
    with (root/'test-review.csv').open('w') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def windows(rows,lo,hi):
    """Keep false positives, including those between rallies."""
    spans=[]
    for r in rows:
        a=max(lo,r['frame60']-50)
        b=min(hi,r['frame60']+61)
        if spans and a<=spans[-1][1]:
            spans[-1][1]=b
        else:
            spans.append([a,b])
    return spans


CANVAS=(29,23,14)
MUTED=(192,180,157)
WHITE=(249,249,243)
MINT=(174,233,89)
STATUS={'correct side':MINT,'wrong side':(68,192,255),'miss':(115,123,255),'extra':(226,162,251)}


def text(img,x,y,words,size=.60,color=WHITE,weight=1):
    cv2.putText(img,words,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,weight,cv2.LINE_AA)


def review_path(xy, points, cuts):
    """Show a missing sample only when one moving yellow spot agrees with the flight."""
    expected = bridge(xy, FPS, cuts)
    frame = points[:, 0].astype(int)
    area = points[:, 3]*points[:, 4]
    moving = (area < 80) & (points[:, 7] > 9) & (points[:, 8] > .4)
    close = np.linalg.norm(points[:, 1:3] - expected[frame], axis=1) < 5
    # Slow background movement can also produce a yellow spot between detections.
    flight = np.zeros(len(xy), bool)
    flight[1:-1] = np.linalg.norm(expected[2:] - expected[:-2], axis=1) >= 4
    candidates = moving & close & flight[frame] & np.isnan(xy[frame, 0])
    recovered = np.bincount(frame[candidates], minlength=len(xy)) == 1
    keep = candidates & recovered[frame]
    path = xy.copy()
    path[frame[keep]] = points[keep, 1:3]
    return path, recovered


def panel(frame,k,rows,lo,hi,xy,recovered):
    h,w=frame.shape[:2]
    if (w,h)!=(1280,720):frame=cv2.resize(frame,(1280,720))
    out=np.full((912,1280,3),CANVAS,np.uint8)
    out[64:784]=frame
    text(out,28,41,'RALLYLENS',.76,MINT,2)
    text(out,224,41,'SMASH HUT    /    DOUBLES    +    CONTACT REVIEW',.58,WHITE)
    sec=k/60
    text(out,926,40,'0.5x     SOURCE',.52,MUTED)
    text(out,1110,42,f'{int(sec//60):02d}:{sec%60:05.2f}',.77,WHITE,2)
    # Show only supported pieces of the trajectory. Leave the shuttle visible.
    i=k-lo
    if np.isfinite(xy[i]).all() and 10<=i<len(xy)-3:
        chunk=xy[i-10:i+1]
        j=len(chunk)-1
        while j>0 and np.linalg.norm(chunk[j]-chunk[j-1])<30:j-=1
        if j<=6 and np.linalg.norm(chunk[j]-chunk[-1])>6:
            coords=np.rint(chunk[j:]*2+[0,64]).astype('int32')
            cv2.polylines(out,[coords[:-1]],False,(180,255,70),2,16)
            cv2.circle(out,tuple(coords[-1]),15,(180,255,70),2,16)
    amber=(68,192,255)
    for age in range(min(i+1,11)):
        if recovered[i-age]:
            text(out,702,41,'CHECK SHUTTLE',.52,amber,2)
            point=tuple(np.rint(xy[i-age]*2+[0,64]).astype('int32'))
            cv2.circle(out,point,15 if not age else 6,amber,2,16)
            break
    r=min(rows,key=lambda row:abs(k-row['frame60']))
    color=STATUS[r['status']]
    y=800
    cv2.line(out,(28,y),(1252,y),(73,63,53),2)
    for item in rows:
        x=28+round((item['frame60']-lo)*1224/(hi-lo))
        cv2.circle(out,(x,y),5 if item is r else 3,STATUS[item['status']],-1,16)
    x=28+round((k-lo)*1224/(hi-lo))
    cv2.line(out,(x,y-6),(x,y+6),WHITE,1,16)
    text(out,30,837,'REFERENCE' + ('   /   INFERRED' if r['basis']=='inferred' else ''),.47,MUTED)
    label='No marked contact'
    if r['marked_side']:
        label=f"{r['marked_side'].capitalize()}  /  {r['shirt']}  /  "+r['marked_shot'].replace('_',' ')
    text(out,30,877,label,.71,WHITE,2)
    text(out,545,837,'PREDICTION   /   SHOT SUGGESTION',.47,MUTED)
    guess='No detection'
    if r['predicted_side']:guess=r['predicted_side'].capitalize()+'  /  '+r['predicted_hint']
    text(out,545,877,guess,.71,WHITE,2)
    text(out,1000,837,'CONTACT + SIDE',.47,MUTED)
    text(out,1000,877,r['status'].upper(),.72,color,2)
    return out


def replay(movie,root):
    rows=comparison(root)
    obs,scans=load(root,['test'])
    validate(movie,obs)
    d=features(scans['test'],obs)
    lo,hi=int(d['frame'][0]),int(d['frame'][-1])+1
    xy,recovered=review_path(d['xy'],subset(obs['yellow'],lo,hi-lo),2*scans['test']['cuts'])
    output=root/'contact-review.mp4'
    tmp=root/'contact-review.partial.mp4'
    command=['ffmpeg','-v','error','-nostdin','-y','-f','rawvideo','-s','1280x912',
             '-pix_fmt','bgr24','-r','30','-i','pipe:0','-an','-c:v','libx264',
             '-crf','19','-threads','4','-preset','veryfast','-pix_fmt','yuv420p',
             '-movflags','+faststart',str(tmp)]
    cap=cv2.VideoCapture(str(movie))
    try:
        with subprocess.Popen(command,stdin=subprocess.PIPE) as pipe:
            for a,b in windows(rows,lo,hi):
                cap.set(cv2.CAP_PROP_POS_FRAMES,a)
                for k in range(a,b):
                    ok,frame=cap.read()
                    if not ok:raise IOError('Incomplete replay')
                    pipe.stdin.write(panel(frame,k,rows,lo,hi,xy,recovered).tobytes())
            pipe.stdin.close()
            if pipe.wait():raise IOError('Could not encode review')
        tmp.replace(output)
    finally:
        cap.release()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('movie',type=Path)
    p.add_argument('root',type=Path)
    args=p.parse_args()
    evidence(args.movie,args.root)
    replay(args.movie,args.root)
