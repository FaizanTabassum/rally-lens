"""Track the shuttle and propose reviewable shots for a near player in local matches."""
import argparse
import csv
import json
from collections import deque, Counter
from pathlib import Path

import cv2
import numpy as np
from research.vision_scan import scan, frames, ROOT, MODELS
from research.rackets import Rackets, paint
from research.shuttle_path import candidates, dense_path
from research.service import free_hand_release
from research.flight import identity, classify_turn
from research.flight_review import report, identity_warning
from research.verify_windows import detector, target

SHOTS={'serve':('Serve',''),'long serve':('Serve','High / long'),'short serve':('Serve','Low / short'),
       'clear':('Clear',''),'lift':('Lift',''),'smash':('Smash',''),'drop':('Drop',''),
       'drive':('Drive',''),'block':('Block',''),'push':('Push',''),'net shot':('Net shot',''),
       'net kill':('Net kill',''),'cross-net':('Cross-net','')}


def json_file(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False))
    tmp.replace(path)


def windows(video, events, start, rate, width, ffmpeg):
    """One sequential decode. Keep only overlapping context around pending events."""
    pending=deque(events)
    if not pending:return
    step=max(1,round(rate/15))
    half=round(.7*rate/step)
    span=half*step
    ring=deque(maxlen=2*span+1)
    end=(events[-1]['frame']+span+2)/rate
    for i,b in enumerate(frames(video,start,end,rate,round(width*1.5),ffmpeg,540)):
        ring.append(b)
        while pending and i>=pending[0]['frame']+span:
            e=pending.popleft()
            if len(ring)==2*span+1:
                yield e,list(ring),step


def focus(frame,model,previous,navy,contact):
    """Try a tighter player crop when other courts or spectators fill the frame."""
    if navy:return target(frame,model,previous,True,contact=contact)
    h,w=frame.shape[:2]
    if previous is None:
        center=contact+np.array([0,.105*h])
    else:
        center=previous[23:25,:2].mean(0)
    half=round(.36*h)
    x,y=np.clip(np.rint(center).astype(int)-half,0,[w-2*half,h-2*half])
    origin=np.array([x,y])
    prior=None
    if previous is not None:
        prior=previous.copy()
        prior[:,:2]-=origin
    q=target(frame[y:y+2*half,x:x+2*half],model,prior,False,
             contact=contact-origin if contact is not None else None)
    if q is not None:
        q[:,:2]+=origin
        if q[23:25,1].mean()>=.43*h:return q
    return target(frame,model,previous,False,contact=contact)


def server_anchor(image,model,contact):
    """Use a contact-centered square when a partner obscures the full body view."""
    h,w=image.shape[:2]
    side=round(.54*h)
    x,y=np.clip(np.rint(contact).astype(int)-side//2,0,[w-side,h-side])
    person=target(image[y:y+side,x:x+side],model,None,False,contact=contact-[x,y])
    if person is None:return None
    person[:,:2]+=[x,y]
    pose=person.copy()
    pose[:,:2]/=1.5
    if identity_warning(cv2.resize(image,(round(w/1.5),360)),np.array([pose])):
        return None
    return person


def player_sequence(clip, step, model, navy, contact, *, release=False, full_frame=False):
    """Anchor at the probable hit. Walk out in both directions without re-acquiring a lost partner."""
    seq=clip[::step]
    mid=len(seq)//2
    people=[None]*len(seq)
    nearby=(mid,mid-1,mid+1,mid-2,mid+2) if navy else (mid,mid-1,mid+1)
    for i in ((mid,) if full_frame else nearby):
        if full_frame:
            anchor=target(seq[i],model,None,False,contact=contact)
        else:
            anchor=focus(seq[i],model,None,navy,contact)
        if anchor is not None:break
    recovered=anchor is None and navy and release
    if recovered:
        i=mid
        anchor=server_anchor(seq[mid],model,contact)
    if anchor is None:return None
    people[i]=anchor
    for direction in (-1,1):
        prev=anchor
        lost=0
        for j in range(i+direction,len(seq) if direction>0 else -1,direction):
            if full_frame:
                person=target(seq[j],model,prev,False)
            elif recovered:
                person=server_anchor(seq[j],model,contact)
            else:
                person=focus(seq[j],model,prev,navy,None)
            if person is None:
                lost+=1
                if lost>=3:break
                continue
            a=prev[23:25,:2].mean(0)
            b=person[23:25,:2].mean(0)
            size=np.linalg.norm(prev[11:13,:2].mean(0)-a)
            if np.linalg.norm(a-b)>max(18,size*.85*(lost+1)):break
            people[j]=prev=person
            lost=0
    for p in people:
        if p is not None:p[:,:2]/=1.5
    return people,recovered


def recover_server(image, poses, model, pose_rate):
    """Require a fresh detection on the contact frame, guided by nearby torso positions."""
    mid=len(poses)//2
    h,w=image.shape[:2]
    torso=[11,12,23,24]
    nearby=[poses[j] for j in range(len(poses)) if j!=mid and
            abs(j-mid)<=.15*pose_rate and poses[j] is not None and
            poses[j][torso,2].min()>.5]
    if not nearby:return None
    ref=nearby[0].copy()
    ref[:,:2]=np.median([p[:,:2] for p in nearby],axis=0)
    center=ref[torso,:2].mean(0)
    size=np.linalg.norm(ref[11:13,:2].mean(0)-ref[23:25,:2].mean(0))
    if size<.08*360:return None
    side=min(h,w,round(5*size*1.5))
    x,y=np.clip(np.rint(center*1.5).astype(int)-side//2,0,[w-side,h-side])
    prior=ref.copy()
    prior[:,:2]=ref[:,:2]*1.5-[x,y]
    person=target(image[y:y+side,x:x+side],model,prior,False)
    if person is None:return None
    person[:,:2]=(person[:,:2]+[x,y])/1.5
    if np.linalg.norm(person[torso,:2].mean(0)-center)>.5*size:return None
    # A partner or spectator can enter the crop. Check the shirt on this frame.
    if identity_warning(cv2.resize(image,(round(w/1.5),360)),np.array([person])):
        return None
    return person


def associate(racket,person,point):
    """Require both the player's hand and the projected shuttle to be close to the same racket."""
    torso=np.linalg.norm(person[11:13,:2].mean(0)-person[23:25,:2].mean(0))
    if torso<12 or not .26<racket['length']/torso<2.2:return None
    options=[(np.linalg.norm(w[:2]-racket['grip'])/torso,side)
             for w,side in zip(person[15:17],['left','right']) if w[2]>.4]
    if not options:return None
    grip,side=min(options)
    face=np.linalg.norm(point-racket['head'])/max(racket['radius'],torso*.13)
    if grip>.56 or face>3.25:return None
    return dict(hand=side,grip_gap=round(float(grip),3),head_gap=round(float(face),3))


def evidence(clip,poses,step,rate,e,net):
    mid=len(clip)//2
    point=np.array([e['x'],e['y']])*1.5
    options=[]
    radius=max(1,round(.07*rate))
    for offset in sorted(range(-radius,radius+1),key=abs):
        p=poses[len(poses)//2+round(offset/step)]
        if p is None:continue
        p=p.copy()
        p[:,:2]*=1.5
        im=clip[mid+offset]
        # Crop around the wrist and shuttle so a small racket survives resizing.
        torso=np.linalg.norm(p[11:13,:2].mean(0)-p[23:25,:2].mean(0))
        h=int(np.clip(5.7*torso,210,im.shape[0]))
        w=min(im.shape[1],round(h*640/384))
        x=int(np.clip(point[0]-w//2,0,im.shape[1]-w))
        y=int(np.clip(point[1]-h//2,0,im.shape[0]-h))
        for racket in net.detect(im[y:y+h,x:x+w],.23):
            for key in ('head','grip','points'):racket[key]=racket[key]+[x,y]
            match=associate(racket,p,point)
            if match is None:continue
            merit=racket['score']-.15*match['head_gap']-.30*match['grip_gap']-.08*abs(offset)
            options.append((merit,offset,racket,match))
        if options and options[-1][0]>.36:break
    if not options:return None
    _,offset,r,match=max(options,key=lambda x:x[0])
    return dict(match,offset=offset,delta_ms=round(1000*offset/rate),score=round(r['score'],3),
                points=(r['points']/1.5).round(2).tolist(),radius=round(float(r['radius']/1.5),2))


def overlap(image,lm,pose,racket):
    """An adjacent doubles partner may project onto the tracked player's wrist."""
    import mediapipe as mp
    if pose is None or not racket:return ''
    grip=np.array(racket['points'][2])*1.5
    hips=pose[23:25,:2].mean(0)*1.5
    frame=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
    for landmarks in lm.detect(frame).pose_landmarks:
        p=np.array([(q.x*image.shape[1],q.y*image.shape[0],q.visibility) for q in landmarks])
        center=p[23:25,:2].mean(0)
        shoulder=p[11:13,:2].mean(0)
        size=np.linalg.norm(center-shoulder)
        if size<.046*image.shape[0] or np.linalg.norm(center-hips)<.65*size:continue
        if any(w[2]>.32 and np.linalg.norm(w[:2]-grip)<size*.82 for w in p[15:17]):
            return 'Another player can reach the racket'
    return ''


def matched_racket(r):
    return bool(r and r['head_gap']<=1.85 and r['score']>=.30 and abs(r['delta_ms'])<=50)


def rally_hint(row, event, size, speed, rate):
    """Compare projected exits in torso lengths. Never interpret these as court speeds."""
    top = row['pose']
    prior = row['stroke']
    height = row['contact_above_shoulder']
    slope = event['slope']
    p = row.get('alternatives', {})
    target = prior.removeprefix('possible ') in ('smash','drop','drive','net shot')
    fallback = 'uncertain' if target or top.endswith('serve') else prior
    if row.get('identity_warning'):
        return 'uncertain'
    outgoing = np.asarray(event.get('outgoing', []),dtype=float)
    if len(event['incoming']) < 3 or len(outgoing) < 3:
        return fallback
    # A track swap can look like a very fast hit. Check the first quarter second.
    segment = outgoing[outgoing[:,0] <= outgoing[0,0]+round(.25*rate)]
    if len(segment) < 3 or not np.isfinite(segment).all():
        return fallback
    dt = np.diff(segment[:,0])
    steps = np.linalg.norm(np.diff(segment[:,1:3],axis=0),axis=1)
    length = steps.sum()
    straight = np.linalg.norm(segment[-1,1:3]-segment[0,1:3])
    if (dt.min() <= 0 or dt.max() > max(2,.1*rate) or length < .25*size or
            steps.max() > .85*length or straight < .72*length):
        row['stroke_evidence'] = 'Check for a jump or reversal in the shuttle track'
        return fallback

    descent = (segment[-1,2]-event['y'])/size
    overhead = sum(p.get(k,0.) for k in ('drop','clear','smash'))
    high = height > .65 and row.get('wrist_above_shoulder',0.) > 0
    if high and descent > .65:
        if speed > 12 and (slope > .32 or (speed > 25 and slope > .18)):
            row['stroke_evidence'] = 'Raised wrist and a fast descending exit'
            return 'possible smash'
        if (3 < speed <= 12 and slope > .15 and len(segment) >= 5 and
                (p.get('drop',0.) >= .35 or (overhead >= .60 and height > 1.))):
            row['stroke_evidence'] = 'Overhead swing with a slower descending exit'
            return 'possible drop'
    if height > .65 and slope < -.34 and speed > 8:
        return 'possible clear'
    if (-.5 < height < .9 and abs(slope) <= .32 and abs(descent) < .8 and
            speed >= 10 and p.get('drive',0.) >= .20 and
            (top == 'drive' or row['racket'] or (top == 'push' and speed >= 14))):
        row['stroke_evidence'] = 'Fast, nearly level exit near shoulder height'
        return 'possible drive'
    if (-.8 < height < .65 and speed <= 9 and abs(descent) < 1. and
            top == 'net shot' and row['pose_score'] >= (.55 if row['racket'] else .70)):
        row['stroke_evidence'] = 'Gentle exit with limited vertical travel and a net-shot pose'
        return 'possible net shot'
    return fallback


def flight_hint(row,e,poses,mid,rate):
    """Estimate only observable shot families. Never infer spin, contact quality or outcome."""
    body=[p for p in poses[max(0,mid-3):mid+2] if p is not None]
    if not body:body=[p for p in poses if p is not None]
    size=float(np.median([np.linalg.norm(p[11:13,:2].mean(0)-p[23:25,:2].mean(0)) for p in body]))
    height=row['contact_above_shoulder']
    speed=e['pixels_per_second']/max(12,size)
    slope=e['slope']
    pre=np.asarray(e['incoming'][-6:])
    dx,dy=0.,0.
    release=e['source']=='release'
    if len(pre)>=4:
        dx,dy=np.ptp(pre[:,1]),pre[-1,2]-pre[0,2]
        # A falling shuttle close to a stationary server, followed by a rapid exit.
        release=(dy>size*.32 and dx<max(8,dy*.74) and np.all(np.diff(pre[:,2])>=-2)
                 and rate*dy/(pre[-1,0]-pre[0,0])<speed*size*.65)
    hip_motion=np.ptp([p[23:25,:2].mean(0) for p in body],axis=0)
    still=len(body)>=2 and np.linalg.norm(hip_motion)<.30*size
    # A long approach from above the shoulders is a rally, even if a defender is standing still.
    if len(e['incoming'])>=7 and min(y for _,_,y in e['incoming'])<e['y']+height*size:
        release=False
    low_exit=height<-.28 and slope<-.2 and speed>4
    hand_drop=bool(release and low_exit and free_hand_release(
        e['incoming'],e.get('frame',mid),rate,poses,mid,row.get('pose_rate',rate),row['racket'],size))
    # A player stepping into a serve can move through the release. Require both
    # the free wrist at the start of the drop and a matched racket at the end.
    supported=still or (hand_drop and np.linalg.norm(hip_motion)<.60*size)
    row.update(exit_speed_px_s=e['pixels_per_second'],exit_slope=round(slope,3),
               release=bool(low_exit and release and supported),height_scale=round(size,1),
               release_evidence='',stroke_evidence='')
    top=row['pose']
    # A high serve needs an observed rise well above the server's shoulders.
    # If depth is unclear retain the serve family and leave its subtype blank.
    rise=max((e['y']-y for _,_,y in e.get('outgoing',[])),default=0.)
    subtype=(top.endswith('serve') and row['pose_score']>=.60 and e['source']!='release-gap'
             and (top!='long serve' or height+rise/max(12,size)>.65))
    if e['source']=='return-gap':
        row['release']=False
        row['stroke_evidence']='Faint contact between a steep approach and a rising return'
        return 'possible lift' if low_exit and slope<-.45 and speed>6 and matched_racket(row['racket']) else 'uncertain'
    if low_exit:
        if row['release'] and (row['wrist_distance']<.9 or row['racket'] or dx<dy*.65 or row['source']=='release'):
            if hand_drop:row['release_evidence']='free wrist and racket'
            elif e.get('release_path') or e['source']=='release':row['release_evidence']='color trace'
            else:row['release_evidence']='falling approach'
            return 'possible '+(top if subtype else 'serve')
        if e['source']=='launch' and still and top.endswith('serve'):
            return 'possible '+(top if subtype else 'serve')
        if slope<-.45 and speed>6 and not still and len(pre)>=3:
            return 'possible lift'
    return rally_hint(row,e,max(12,size),speed,rate)


def propose(row):
    """Separate machine suggestions, stricter drafts and explicit reviewer decisions."""
    reasons=[]
    top=row['pose']
    if row.get('identity_warning'):reasons.append('player unclear')
    if row.get('server_recovered'):reasons.append('check recovered player')
    if row['source'] in ('release-gap','return-gap'):reasons.append('gap in outgoing flight')
    if row['visibility']<.75:reasons.append('pose gaps')
    if row['pose_score']<.70 or row['timing_votes']<2:reasons.append('uncertain pose')
    hint=row['stroke'].removeprefix('possible ') if row['stroke'].startswith('possible ') else ''
    if not hint or hint!=top:reasons.append('check flight')
    if row['source']=='launch' and not hint.endswith('serve'):reasons.append('approach missing')
    if hint.endswith('serve') and not row['release']:reasons.append('release missing')
    if not matched_racket(row['racket']):
        reasons.append('racket unclear')
    shot,variation=SHOTS.get(hint,('',''))
    suggestion=shot
    if row.get('identity_warning'):shot=variation=''
    return dict(suggestion=suggestion,status='review' if reasons or not shot else 'draft',shot=shot,variation=variation,
                reasons=reasons,reviewed=False)


def analyze_event(clip,step,e,rate,navy,landmarker,model,net):
    scale=1.5
    release=bool(e.get('release_path') or e['source']=='release')
    point=np.array([e['x'],e['y']])*scale
    sequence=player_sequence(clip,step,landmarker,navy,point,release=release)
    if sequence is None and navy and e['source']=='return-gap':
        # A lunge can obscure the shirt in the tight crop. Recheck the full
        # contact frame, keeping the same wrist and shirt checks below.
        sequence=player_sequence(clip,step,landmarker,navy,point,full_frame=True)
    if sequence is None:return None
    poses,recovered=sequence
    mid=len(poses)//2
    if navy and release and (
            poses[mid] is None or poses[mid][[11,12,23,24],2].min()<.4):
        server=recover_server(clip[len(clip)//2],poses,landmarker,rate/step)
        if server is not None:
            poses[mid]=server
            recovered=True
    row=classify_turn(e,poses,mid,rate/step,model,sparse=True)
    if row is None:return None
    racket=evidence(clip,poses,step,rate,e,net)
    b=clip[len(clip)//2]
    image=cv2.resize(b,(round(b.shape[1]/scale),360),interpolation=cv2.INTER_AREA)
    array=np.array([p if p is not None else np.zeros((33,3)) for p in poses],dtype='f')
    row.update(visibility=round(sum(p is not None for p in poses)/len(poses),2),pose_rate=rate/step,
               racket=racket,source=e['source'],server_recovered=recovered,frame=e['frame'],t=e['time'],
               identity_warning=identity_warning(image,array) if navy else '',
               shuttle_xy=[round(e['x'],2),round(e['y'],2)])
    row['identity_warning']=row['identity_warning'] or overlap(b,landmarker,poses[mid],racket)
    row['stroke']=flight_hint(row,e,poses,mid,rate)
    row['automatic']=propose(row)
    for name,color in [('incoming',(250,194,80)),('outgoing',(55,230,255))]:
        pts=[[x,y] for t,x,y in e[name] if abs(t-e['frame'])<=.24*rate]
        if len(pts)>1:cv2.polylines(image,[np.rint(pts).astype('int32')],False,color,2,cv2.LINE_AA)
    if racket:
        paint(image,racket,(243,104,232))
    cv2.circle(image,(round(e['x']),round(e['y'])),8,(255,255,255),1,cv2.LINE_AA)
    if poses[mid] is not None:
        cv2.circle(image,tuple(poses[mid][11:13,:2].mean(0).round().astype(int)),5,(105,245,115),2)
    return row,image,array


def review(video,output,task,model_path,navy=False,ffmpeg='ffmpeg',models=MODELS,hand=None):
    with np.load(output/'scan.npz',allow_pickle=False) as data:
        if data['source'].item()!=identity(video):raise ValueError('Video changed since scan')
        ts=data['times']
        rate=float(data['fps'])
        native=float(data['native'])
        width=int(data['width'])
        raw=data['peaks']
        paths,colour,events=candidates(raw,rate,data['cuts'],data['yellow'])
    for event in events:event['time']=round(float(ts[event['frame']]),5)
    observed=dense_path(paths,rate)
    with (output/'shuttle.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['sample','seconds','x_px','y_px','status','heatmap_peak','width','height'])
        for i,t in enumerate(ts):
            x,y,fill=observed.get(i,('','',False))
            w.writerow([i,round(float(t),6),x,y,'missing' if i not in observed else 'interpolated' if fill else 'observed',round(float(raw[i,2]),5),width,360])
    print(video.name,len(paths),'shuttle tracks',len(events),'candidates',flush=True)
    json_file(output/'turns.json',events)
    model=json.loads(model_path.read_text())
    net=Rackets(models)
    rows=[]
    with detector(task) as lm:
        for e,clip,step in windows(video,events,float(ts[0]),rate,width,ffmpeg):
            result=analyze_event(clip,step,e,rate,navy,lm,model,net)
            if result is None:continue
            row,image,array=result
            if hand and row['racket'] and row['racket']['hand']!=hand:
                row['identity_warning']='Racket matched to the other hand. Check for a partner'
                row['automatic']=propose(row)
            rows.append(row)
            if not cv2.imwrite(str(output/f"{row['frame']}.jpg"),image):raise IOError('Preview write failed')
            np.save(output/f"{row['frame']}.npy",array)
    summary=dict(video=video.name,navy=navy,hand=hand,fps=native,sample_rate=rate,start=float(ts[0]),seconds=len(ts)/rate,
                 frames=len(ts),tracks=len(paths),yellow_tracks=len(colour),observed=sum(not p[2] for p in observed.values()),
                 interpolated=sum(p[2] for p in observed.values()),turns=len(events),version=model['version'])
    return save_review(video,output,summary,rows)


def save_review(video,output,summary,rows):
    navy=summary['navy']
    summary.update(proposals=len(rows),rackets=sum(bool(r['racket']) for r in rows),
                   drafts=sum(r['automatic']['status']=='draft' for r in rows),
                   labeled=sum(bool(r['automatic']['shot']) for r in rows),
                   suggestions=dict(Counter(r['stroke'] for r in rows)))
    json_file(output/'summary.json',summary)
    json_file(output/'events.json',rows)
    json_file(output/'auto-labels.json',[dict(
        source=video.stem,player='Navy blue' if navy else 'Near player',t=r['t'],
        pose=r['pose'],pose_score=r['pose_score'],alternatives=r['alternatives'],
        flight=r['flight'],stroke_evidence=r.get('stroke_evidence',''),shuttle_xy=r['shuttle_xy'],racket=r['racket'],
        release=r.get('release',False),release_evidence=r.get('release_evidence',''),
        server_recovered=r.get('server_recovered',False),
        player_warning=r['identity_warning'],**r['automatic']) for r in rows])
    report(video,output)
    print(summary,flush=True)
    return summary


def default_model(root=ROOT):
    desktop=root/'data/strokes/current.json'
    temporal=root/'data/temporal-mobile/candidate/mobile.json'
    for path in (desktop,temporal):
        if path.is_file():
            return path
    return root/'artifacts/mobile.json'


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('video',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--task',required=True,type=Path)
    cli.add_argument('--model',type=Path,default=default_model())
    cli.add_argument('--navy',action='store_true')
    cli.add_argument('--preview',action='store_true',help='Save an annotated H.264 video alongside the review')
    cli.add_argument('--hand',choices=['left','right'],help='Flag matches on the opposite wrist')
    cli.add_argument('--yellow',action='store_true',help='Also track yellow shuttle candidates by colour')
    cli.add_argument('--ffmpeg',default='ffmpeg')
    cli.add_argument('--start',type=float,default=0.)
    cli.add_argument('--seconds',type=float)
    a=cli.parse_args()
    scan(a.video,a.out/'scan.npz',a.start,a.seconds,a.ffmpeg,yellow=a.yellow or a.navy)
    review(a.video,a.out,a.task,a.model,a.navy,a.ffmpeg,hand=a.hand)
    if a.preview:
        from research.vision_preview import preview
        preview(a.video,a.out,a.ffmpeg)
        report(a.video,a.out)
