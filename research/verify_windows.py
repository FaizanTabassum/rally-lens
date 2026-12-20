"""Local pose and yellow shuttle evidence for review, never ground truth."""
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np

from shuttle import track_frames
from events import geometry, launches, pickups
from predict import probabilities, pose_windows, overhead_motion
from replay import contact_candidates, find_candidates, near_player

WEIGHTS = Path(__file__).resolve().parents[1]/'artifacts'


def detector(model):
    opts = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)), num_poses=4)
    return mp.tasks.vision.PoseLandmarker.create_from_options(opts)


def shirt_coverage(mask, torso, size):
    # A forearm often covers the exact centre of the shirt near impact.
    x,y = np.rint(torso.mean(0) * [mask.shape[1]/size[0],mask.shape[0]/size[1]]).astype(int)
    r = max(4,round(float(np.ptp(torso[:,1]))*mask.shape[0]/size[1]*.38))
    if not (0 <= x < mask.shape[1] and 0 <= y < mask.shape[0]):
        return 0.
    return float(mask[max(0,y-r):y+r,max(0,x-r):x+r].mean())


def target(frame, model, previous, navy, contact=None):
    h,w = frame.shape[:2]
    left,right = 0,w
    if navy:
        small = cv2.resize(frame,(640,360),interpolation=cv2.INTER_AREA)
        b,g,r = cv2.split(small.astype('int16'))
        mask = ((b-r>32)&(b-g>14)&(r<105)&(b>60)).astype('uint8')
        mask[:115] = 0
        choices = []
        for x,y,width,height,area in cv2.connectedComponentsWithStats(mask)[2][1:]:
            if area<130 or height<15 or y>255:
                continue
            mid = (x+width/2)*w/640
            distance = abs(mid-previous[23:25,0].mean()) if previous is not None else 0
            choices.append((area/(1+distance/70),mid))
        if not choices:
            return None
        mid = max(choices)[1]
        left,right = max(0,int(mid-.33*h)),min(w,int(mid+.33*h))
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame[:,left:right],cv2.COLOR_BGR2RGB))
    people = []
    for landmarks in model.detect(image).pose_landmarks:
        p = np.array([(left+q.x*(right-left),q.y*h,q.visibility) for q in landmarks])
        torso = p[[11,12,23,24],:2]
        center = torso.mean(0)
        if navy:
            x,y = center.astype(int)
            r = max(3,int(np.ptp(torso[:,1])*.19))
            patch = frame[max(0,y-r):y+r,max(0,x-r):x+r]
            if not patch.size:
                continue
            b,g,red = np.median(patch,axis=(0,1))
            if abs(x-mid)>.1*h:
                continue
            if (b-red < 30 or b-g < 13 or red>120) and shirt_coverage(mask,torso,(w,h)) < .33:
                continue
        if previous is not None:
            last = previous[23:25,:2].mean(0)
            if np.linalg.norm(p[23:25,:2].mean(0)-last) > .16*h:
                continue
        people.append(p)
    if contact is not None and previous is None:
        # At a new contact the nearer doubles partner may be waiting.
        ranked=[]
        for person in people:
            if near_player([person],None,h) is None:
                continue
            size=np.linalg.norm(person[11:13,:2].mean(0)-person[23:25,:2].mean(0))
            distances=[np.linalg.norm(w[:2]-contact) for w in person[15:17] if w[2]>.4]
            if distances and size>.045*h:
                ranked.append((min(distances)/size,person))
        ranked.sort(key=lambda r:r[0])
        if not ranked or ranked[0][0]>2.25 or (len(ranked)>1 and ranked[1][0]-ranked[0][0]<.18):
            return None
        return ranked[0][1]
    return near_player(people,previous,h)


def yellow(frame):
    mask = cv2.inRange(cv2.cvtColor(frame,cv2.COLOR_BGR2HSV),(21,68,130),(44,255,255))
    _,_,stats,centers = cv2.connectedComponentsWithStats(mask)
    spots = [xy for (_,_,w,h,area),xy in zip(stats[1:],centers[1:])
             if 3<=area<=280 and max(w,h)<42]
    return spots


def moving_spots(samples, scale):
    # Exclude recurring static objects, including the yellow net post.
    points = {}
    for i,spots in enumerate(samples):
        unique = [p for p in spots if sum(any(np.linalg.norm(q-p)<4 for q in others)
                                         for others in samples)<len(samples)*.4]
        if len(unique)==1:
            points[i] = unique[0]*scale
    return points


def released_serves(poses, body, spots, rate):
    """A short hand release followed by rapid upward flight near a still hitter."""
    for i,point in spots.items():
        if i<4 or body[i] is None or not all(k in spots for k in (i-2,i+1,i+2,i+3)):
            continue
        shoulder,hip,leg = body[i]
        wrists = [q[:2] for q in poses[i][15:17] if q[2]>.45]
        if not wrists or min(np.linalg.norm(point-w) for w in wrists)>leg:
            continue
        if abs(point[1]-hip[1])>.55*leg or point[1]-spots[i-2][1]<.1*leg:
            continue
        prior = [b[1] for b in body[max(0,i-round(.45*rate)):i] if b is not None]
        if len(prior)<3 or np.linalg.norm(np.ptp(prior,axis=0))>.3*leg:
            continue
        rise = [spots[j][1]-spots[j+1][1] for j in range(i,i+3)]
        if min(rise)>0 and sum(rise)>.7*leg:
            yield i


def examine(cap, t, fps, model, navy, white=False):
    step = max(1,round(fps/15))
    rate = fps/step
    half = round(rate)
    first = round(t*fps)-half*step
    if first<0 or first+2*half*step>=cap.get(7):
        return dict(reason='incomplete window'), []
    cap.set(1,first)
    frames, poses, samples, sharp = [], [], [], []
    previous = None
    for k in range(2*half*step+1):
        if not cap.grab():
            raise IOError('video decode failed')
        if k%step:
            continue
        ok,frame = cap.retrieve()
        if not ok:
            raise IOError('frame decode failed')
        small = cv2.resize(frame,(640,360),interpolation=cv2.INTER_AREA)
        # Standardize pose input across 4K and HD sources. Measure sharpness on the original.
        scale = np.array(frame.shape[1::-1])/[640,360]
        p = target(small if white else frame,model,previous,navy)
        if p is not None:
            previous = p
            if white:
                p = p.copy()
                p[:,:2] *= scale
            x,y = p[[11,12,23,24],:2].mean(0).astype(int)
            r = max(10,int(np.linalg.norm(p[11,:2]-p[23,:2])))
            crop = frame[max(0,y-r):y+r,max(0,x-r):x+r]
            if crop.size:
                sharp.append(cv2.Laplacian(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),cv2.CV_32F).var())
        poses.append(p)
        if all(q is None for q in poses[-3:]):
            previous = None
        frames.append(small)
        if not white:
            samples.append(yellow(small))
    if white:
        spots = {j:np.asarray(xy)*scale for j,xy in track_frames(frames,rate).items()}
    else:
        spots = moving_spots(samples,scale)
    body = [geometry(p) for p in poses]
    visible = sum(g is not None for g in body)/len(body)
    blur = float(np.median(sharp)) if sharp else 0
    row = dict(visibility=round(visible,2),sharpness=round(blur,1),shuttle_frames=len(spots))
    def fail(reason):
        return dict(row,reason=reason), []
    if visible<.6:
        return fail('target obscured or lost')
    if blur<8:
        return fail('low sharpness')
    turns = contact_candidates(poses,spots,rate)
    serves = list(launches(body,spots,rate)) + list(released_serves(poses,body,spots,rate))
    reaches = list(pickups(poses,body,spots,rate))
    for kind,indices in [('flight turn',turns),('launch',serves),('pickup',reaches),
                         ('wrist motion',find_candidates(poses,rate))]:
        valid = [i for i in indices if abs(i-half)<=.5*rate and body[i] is not None]
        if valid:
            break
    else:
        return fail('no swing evidence')
    i = min(valid,key=lambda j:abs(j-half))
    vectors = pose_windows(poses,i,rate)
    if len(vectors)<2:
        return fail('insufficient pose context')
    row.update(event=round((first+i*step)/fps,3),evidence=kind,
               overhead=bool(overhead_motion(poses,i,rate)))
    for name in ('stroke','backhand'):
        labels,scores = probabilities(np.stack(vectors),WEIGHTS/(name+'.npz'))
        mean = scores.mean(0)
        j = mean.argmax()
        row[name+'_score'] = round(float(mean[j]),3)
        row[name] = str(labels[j]) if mean[j]>=.7 and (scores.argmax(1)==j).sum()>=2 else 'uncertain'
    row['pose_prediction'] = row['stroke']
    if kind=='launch' and i+4 in spots and spots[i][1]-spots[i+4][1]>body[i][2]:
        row['flight'] = 'steep rise'
    if kind=='pickup':
        row['stroke']='pickup'
    elif kind=='launch' and 'serve' not in row['stroke']:
        row['stroke']='possible serve'
    elif row['stroke'] in ('clear','smash','drop') and not row['overhead']:
        row['stroke']='uncertain'
    for j,p in enumerate(poses):
        if p is not None:
            x,y = (p[11:13,:2].mean(0)*[640,360]/frame.shape[1::-1]).astype(int)
            cv2.circle(frames[j],(x,y),5,(255,198,0),2)
    return dict(row,reason='review'), frames
