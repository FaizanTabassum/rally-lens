"""Conservative coaching hints. Reviewed labels remain independent of these estimates."""
import numpy as np
from predict import logits, pose_windows


def footwear(clip, poses, step):
    """Track colour at visible feet over multiple pose samples, not the whole floor."""
    red = light = 0
    for image,p in zip(clip[::step],poses,strict=True):
        if p is None or p[[11,12,23,24],2].min()<.55:continue
        size=np.linalg.norm(p[11:13,:2].mean(0)-p[23:25,:2].mean(0))*1.5
        if size<16:continue
        r=max(3,round(.21*size))
        seen_red=seen_light=False
        for side in (0,1):
            ids=[i for i in [27+side,29+side,31+side] if p[i,2]>=.55]
            if len(ids)<2:continue
            x,y=np.rint(p[ids,:2].mean(0)*1.5).astype(int)
            if not (r<=x<image.shape[1]-r and r<=y<image.shape[0]-r):continue
            b,g,c=image[y-r:y+r,x-r:x+r].astype('int16').transpose(2,0,1)
            seen_red |= ((c>=105)&(c-b>45)&(c-g>50)).mean()>.06
            seen_light |= ((c>=145)&(g>=135)&(b>=110)&(abs(g-c)<32)&(abs(b-c)<52)).mean()>.12
        red+=int(seen_red)
        light+=int(seen_light and not seen_red)
    if red>=3:return 'red'
    if not red and light>=3:return 'light'
    return ''


def service_shape(row,event):
    """Offer a flight-based variation only for a verified release with a clean exit."""
    if not row.get('release') or not row.get('racket'):return ''
    line=np.asarray(event.get('outgoing',[]),float)
    if len(line)<5 or not np.isfinite(line).all():return ''
    dt=np.diff(line[:,0])
    if min(dt)<=0 or max(dt)>2:return ''
    size=max(12,row['height_scale'])
    rise=(event['y']-line[:,2].min())/size
    span=abs(line[-1,1]-event['x'])/size
    speed=event['pixels_per_second']/size
    above=rise+row['contact_above_shoulder']
    slope=event['slope']
    short=row['pose']=='short serve' and row['pose_score']>=.65
    # Backhand setup followed by a steep fast rise is a possible flick.
    if short and speed>13 and above>1.6 and slope<-.48:return 'Flick'
    if speed>=15 and span>=2 and -.36<=slope<.05 and above<.7:return 'Drive'
    if short and speed<15 and -.5<above<.6 and span>1:return 'Low / short'
    if row['pose']=='long serve' and row['pose_score']>.65 and above>1 and slope<-.55:
        return 'High / long'
    return ''


def swing_side(poses, mid, racket, backhand):
    """Corroborate the annotation score with an anatomical, camera-relative check."""
    right=racket.get('hand')=='right'
    if racket.get('hand') not in ('left','right'):return ''
    yes=no=0
    for p in poses[max(0,mid-1):mid+2]:
        if p is None:continue
        wrist=16 if right else 15
        if p[[11,12,23,24,wrist],2].min()<.60:continue
        shoulders=p[11:13,:2].mean(0)
        scale=np.linalg.norm(shoulders-p[23:25,:2].mean(0))
        across=p[12,0]-p[11,0]
        if scale<12 or abs(across)<.27*scale:continue
        reach=(p[wrist,0]-shoulders[0])*np.sign(across)*(1 if right else -1)/scale
        yes+=int(reach>.24)
        no+=int(reach<-.16)
    if backhand>=.90 and no>=2:return 'Backhand'
    if backhand<=.10 and yes>=2:return 'Forehand'
    return ''


def subtype(model, x, family):
    # Evaluate within a confirmed family. These are conditional scores.
    if 'detail_member' in model:
        detail=dict(model['models'][model['detail_member']])
        detail.pop('families',None)
    else:
        detail=model.get('detail_model')
    if not detail:return ''
    options={'Smash':{'殺球':'Full','點扣':'Stick'},
             'Drive':{'平球':'','防守回抽':'Defensive','小平球':'Soft','後場抽平球':''}}
    if family not in options:return ''
    keys=options[family]
    z=logits(detail,x)[:,[detail['labels'].index(k) for k in keys]]
    p=np.exp(z-z.max(1,keepdims=True))
    p=(p/p.sum(axis=1,keepdims=True)).mean(0)
    return list(keys.values())[p.argmax()] if p.max()>=.85 else ''


def enrich(row, event, poses, model):
    """Keep secondary suggestions review-only, including disagreements about the hitter."""
    result=row['automatic']
    if not result['shot'] or row.get('identity_warning') or 'side_model' not in model:return
    racket=row.get('racket')
    if not racket or racket['score']<.30 or racket['head_gap']>1.85 or abs(racket['delta_ms'])>50:return
    mid=len(poses)//2
    family=result['shot']
    variation=''
    if family=='Serve':
        variation=service_shape(row,event)
    samples=pose_windows(poses,mid,row['pose_rate'])
    if len(samples)>=2:
        x=np.stack(samples)[:,:288].reshape(-1,24,12).transpose(0,2,1)
        m=model['side_model']
        z=logits(m,x)
        p=np.exp(z-z.max(1,keepdims=True))
        backhand=float((p/p.sum(axis=1,keepdims=True))[:,m['labels'].index('backhand')].mean())
        side=swing_side(poses,mid,racket,backhand)
        if side:result['side']=side
        if family in ('Smash','Drive') and row['pose']==family.lower() and row['timing_votes']>=2:
            variation=subtype(model,x,family)
    # A moderate downward contact with a compact swing can be a half smash.
    # Show the ambiguity without turning a stick smash into a half-smash label.
    if family=='Smash' and variation=='Stick' and event['pixels_per_second']/row['height_scale']<20:
        result['variation_check']='Compact smash. Check stick versus half smash on replay.'
        variation=''
    if variation and not result['variation']:result['variation']=variation
    if variation or result.get('side') or result.get('variation_check'):
        result['status']='review'
        result['reasons'].append('confirm stroke details')
