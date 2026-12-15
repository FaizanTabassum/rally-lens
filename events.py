"""Offline near-player event proposals for a fixed rear camera."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Event:
    frame: int
    kind: str
    label: str


def geometry(q, ankle_visibility=.4):
    if q is None or min(q[[11,12,23,24],2]) < .4 or min(q[27:29,2]) < ankle_visibility:
        return None
    shoulder = q[11:13,:2].mean(0)
    hip = q[23:25,:2].mean(0)
    leg = q[27:29,1].mean() - hip[1]
    if leg >= 10:
        return shoulder, hip, leg


def settled(body, i, fps):
    window = body[max(0,i-round(.9*fps)):max(0,i-round(.12*fps))]
    valid = [g for g in window if g is not None]
    if len(valid) < .5*fps:
        return False
    hips = np.array([g[1] for g in valid])
    return np.linalg.norm(np.ptp(hips, axis=0)) < .4*np.median([g[2] for g in valid])


def moving(track, start, stop, scale):
    path = np.array([track[j] for j in range(start,stop) if j in track])
    if len(path) < 4:
        return False
    # Ignore isolated jumps between unrelated tracks.
    chunks = np.split(path, np.where(np.linalg.norm(np.diff(path,axis=0),axis=1) > scale)[0]+1)
    return any(len(c)>=3 and np.linalg.norm(np.ptp(c,axis=0)) > .45*scale for c in chunks)


def pickups(poses, body, track, fps):
    reaches = []
    for i,g in enumerate(body):
        if g is None:
            continue
        shoulder, hip, leg = g
        depth = max(((w[1]-hip[1])/leg for w in poses[i][15:17] if w[2]>.5), default=0)
        bend = (hip[1]-shoulder[1])/leg
        if bend < .47 and depth > .33:
            if not reaches or i-reaches[-1][-1][1] > .2*fps:
                reaches.append([])
            reaches[-1].append((depth-bend,i))
    for group in reaches:
        if len(group) < max(2,round(.13*fps)):
            continue
        _,i = max(group)
        leg = body[i][2]
        # A low lunge in live play can look like a floor reach.
        if moving(track,i-round(.55*fps),i,leg) or moving(track,i,i+round(.45*fps),leg):
            continue
        yield i


def launches(body, track, fps):
    """Find new rising tracks close to a stationary player's waist."""
    last = -fps
    for i in sorted(track):
        if i-last < fps or body[i] is None:
            continue
        shoulder,hip,leg = body[i]
        point = np.asarray(track[i])
        if np.linalg.norm(point-hip) > 1.15*leg or point[1] < shoulder[1]-.15*leg:
            continue
        flight = np.array([track[j] for j in range(i,i+round(.3*fps)) if j in track])
        if len(flight)<max(4,round(.23*fps)) or point[1]-flight[-1,1] < .3*leg:
            continue
        if np.linalg.norm(point-hip) > .95*leg or shoulder[1] > hip[1]-.5*leg:
            continue
        if np.count_nonzero(flight[:,1] < point[1]-.2*leg) < 3:
            continue
        # A short occlusion at impact can masquerade as a new launch.
        occupied = sum(j in track for j in range(i-round(.8*fps),i))
        if occupied >= .25*fps or moving(track,i-round(.8*fps),i,leg) or not settled(body,i,fps):
            continue
        last = i
        yield i


def detect(poses, track, fps, contacts, predict):
    body = [geometry(q) for q in poses]
    result = []
    for frames,kind in [(pickups(poses,body,track,fps),'pickup'),
                        (launches(body,track,fps),'serve')]:
        for i in frames:
            # A quick flick just after a pickup is often a handoff.
            if kind == 'serve' and any(e.kind == 'pickup' and 0 < i-e.frame < 1.5*fps for e in result):
                continue
            if all(abs(e.frame-i) > .65*fps for e in result):
                result.append(Event(i,kind,kind.capitalize()+'?'))
    for i in contacts:
        if any(abs(e.frame-i) <= .45*fps and e.kind in ('pickup','serve') for e in result):
            continue
        label, _ = predict(poses,track,i,fps)
        if 'serve' in label.lower():
            # A pose vote alone cannot establish the start of a rally.
            label = 'Review contact'
            kind = 'review'
        else:
            kind = 'hit'
            if label == 'Uncertain':
                label = 'Hit - stroke unclear'
        result.append(Event(i,kind,label))
    return sorted(result,key=lambda e:e.frame)


def swing_evidence(poses, track, peak, fps):
    """Support wrist peaks across short gaps in the shuttle track."""
    radius = round(.33*fps)
    window = [q for q in poses[max(0,peak-radius):peak+radius+1]
              if q is not None and min(q[[11,12,23,24],2]) > .5]
    if len(window) < max(3,round(.25*fps)):
        return False
    scale = np.median([np.linalg.norm(q[11:13,:2].mean(0)-q[23:25,:2].mean(0))
                       for q in window])
    if scale < 8:
        return False
    reach = height = 0
    for wrist,shoulder in ((15,11),(16,12)):
        arm = np.array([q[wrist,:2]-q[shoulder,:2] for q in window if q[wrist,2]>.5])
        if len(arm) >= 3:
            reach = max(reach, np.linalg.norm(np.ptp(arm,axis=0))/scale)
            height = max(height,-arm[:,1].min()/scale)
    if reach < .8:
        return False

    def flight(start,stop):
        # Require a coherent moving segment, not scattered TrackNet detections.
        stamps = [j for j in range(peak+round(start*fps), peak+round(stop*fps)) if j in track]
        if len(stamps) < max(4,round(.25*fps)):
            return False
        points = np.array([track[j] for j in stamps])
        breaks = (np.diff(stamps) > max(2,round(.1*fps))) | (
            np.linalg.norm(np.diff(points,axis=0),axis=1) > 1.3*scale)
        return any(len(c)>=max(4,round(.2*fps)) and
                   np.linalg.norm(np.ptp(c,axis=0)) > .7*scale
                   for c in np.split(points,np.flatnonzero(breaks)+1))

    incoming = flight(-.8,-.1)
    outgoing = flight(.1,.8)
    # A continuous descending path beyond the player is evidence of a miss.
    if not outgoing:
        tail = [track[j] for j in range(peak-round(.3*fps),peak+round(.1*fps)+1)
                if j in track]
        if len(tail) >= max(4,round(.2*fps)):
            hip = np.median([q[23:25,:2].mean(0) for q in window],axis=0)
            delta = np.diff(tail,axis=0)
            if (np.mean(delta[:,1]>0) >= .8 and tail[-1][1]>hip[1] and
                    np.linalg.norm(tail[-1]-hip)>3*scale):
                return False
    return (incoming and (outgoing or flight(-.4,.2) or reach >= 1.0)
            or (outgoing and height > .65))


def brief_pickups(poses, track, fps, peaks, known):
    """Look for brief floor reaches near wrist peaks during quiet periods."""
    prior = list(known)
    for t in sorted(peaks):
        if any(abs(e.frame-t) < 1.2*fps for e in prior):
            continue
        if sum(j in track for j in range(t-round(.5*fps),t)) > .15*fps:
            continue
        if sum(j in track for j in range(t,t+round(.5*fps))) > .2*fps:
            continue
        reaches = []
        for j in range(max(0,t-round(.5*fps)), min(len(poses),t+round(.4*fps))):
            q = poses[j]
            body = geometry(q, ankle_visibility=.3)
            if body is None:
                continue
            shoulder,hip,leg = body
            if hip[1]-shoulder[1] >= .5*leg:
                continue
            if any(w[2]>.25 and w[1]-hip[1]>.2*leg for w in q[15:17]):
                reaches.append(j)
        if len(reaches)<max(2,round(.06*fps)):
            continue
        if not any(any(w[2]>.5 and w[1]>poses[j][23:25,1].mean() for w in poses[j][15:17]) for j in reaches):
            continue
        # Timestamp the wrist movement. The bend may precede the scoop.
        event = Event(t,'pickup','Possible pickup')
        prior.append(event)
        yield event


def rally_events(poses, track, fps, contacts, predict, peaks):
    """Reconcile sharp contacts, wrist peaks and non-play events."""
    base = detect(poses,track,fps,contacts,predict)
    events = [e for e in base if e.kind in ('pickup','serve')]
    events.extend(brief_pickups(poses,track,fps,peaks,base))
    anchors = [e for e in base if e.kind in ('hit','review')]
    turns = [Event(t,'hit','Flight turn?') for t in flight_turns(poses,track,fps)
             if all(abs(t-j)>.6*fps for j in peaks)]
    proposals = anchors + turns + [Event(t,'hit','Hit?') for t in peaks]
    for candidate in proposals:
        t = candidate.frame
        if any(abs(e.frame-t) <= (.8 if e.kind=='serve' else .48)*fps for e in events):
            continue
        # A player walking back toward a rear camera can be juggling the shuttle.
        span = round(.4*fps)
        facing = [(q[12,0]-q[11,0])/max(1,np.linalg.norm(q[11,:2]-q[23,:2]))
                  for q in poses[max(0,t-span):t+span+1]
                  if q is not None and min(q[[11,12,23],2])>.5]
        if len(facing) >= .4*fps and np.median(facing)<-.35:
            continue
        if any(e.kind=='pickup' and 0<t-e.frame<2.5*fps for e in events) and not any(
                e.kind=='serve' and 0<t-e.frame<2.5*fps for e in events):
            continue
        if candidate.label == 'Hit?' and not swing_evidence(poses,track,t,fps):
            continue
        if candidate.kind == 'review' and swing_evidence(poses,track,t,fps):
            candidate = Event(t,'hit','Hit - stroke unclear')
        events.append(candidate)
    return sorted(events,key=lambda e:e.frame)


def flight_turns(poses, track, fps):
    """Recover returns with a hidden wrist from a continuous V-shaped path."""
    d = max(2,round(.13*fps))
    ranked = []
    for i in track:
        if i-d not in track or i+d not in track:
            continue
        g = geometry(poses[i])
        if g is None:
            continue
        _,hip,leg = g
        xy = np.asarray(track[i])
        before,after = xy-track[i-d],track[i+d]-xy
        if before[1]<.25*leg or after[1]>-.25*leg or before@after>0:
            continue
        if np.linalg.norm(xy-hip)>1.5*leg or xy[1]<hip[1]-leg:
            continue
        if min((np.linalg.norm(xy-w[:2]) for w in poses[i][15:17] if w[2]>.4),
               default=np.inf) > leg:
            continue
        path = [track[j] for j in range(i-d,i+d+1) if j in track]
        if len(path)<2*d or np.linalg.norm(np.diff(path,axis=0),axis=1).max()>1.2*leg:
            continue
        ranked.append((np.linalg.norm(before-after)/leg,i))
    kept = []
    for _,i in sorted(ranked,reverse=True):
        if all(abs(i-j)>.55*fps for j in kept):
            kept.append(i)
    return sorted(kept)


def consolidate(events, fps):
    """Keep stronger evidence when two proposals may describe the same swing."""
    hits = [e for e in events if e.kind=='hit']
    priority = {'Hit?':2,'Flight turn?':1}
    keep = []
    for e in sorted(hits,key=lambda x:priority.get(x.label,0)):
        if all(abs(e.frame-other.frame)>.8*fps for other in keep):
            keep.append(e)
    return [e for e in events if e.kind!='hit' or e in keep]
