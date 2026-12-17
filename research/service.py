"""Recover visible hand releases separated from an upward flight by blur."""
import numpy as np


def release_events(points, lines, turns, fps):
    # A free-falling shuttle can disappear against the shirt. Seek a compact
    # sequence of downward observations immediately before a rising arc.
    taken = {e['frame'] for e in turns}
    frames = points[:,0]
    for line in lines:
        start,x,y = line[0]
        end,u,v = line[min(len(line)-1,max(4,round(.12*fps)))]
        if y < 130 or y-v < 28 or any(abs(start-t) < fps*.25 for t in taken):
            continue
        lo,hi = np.searchsorted(frames,[start-.36*fps,start])
        nearby = points[lo:hi]
        moving = nearby[(nearby[:,5]>=60) & (nearby[:,3]*nearby[:,4]>=8)
                        & (abs(nearby[:,1]-x)<48) & (abs(nearby[:,2]-y)<55)]
        for k,a,b,*_ in moving[::-1]:
            if start-k>.1*fps or b<y or (x-a)*(u-x)<-80:
                continue
            prior = moving[(moving[:,0]<k)&(abs(moving[:,1]-a)<16)
                           &(moving[:,2]<b)&(moving[:,2]>=b-42)]
            if len(np.unique(prior[:,0]))<3 or b-prior[:,2].min()<12:
                continue
            # Allow a short occlusion, but require the visible exit to point
            # back to this release rather than a different player or object.
            if np.max(np.diff(np.append(prior[:,0],k))) > .15*fps:
                continue
            gap=np.array([x-a,y-b])
            exit_vector=np.array([u-x,v-y])
            if np.linalg.norm(gap)>12 and gap@exit_vector < .8*np.linalg.norm(gap)*np.linalg.norm(exit_vector):
                continue
            if np.count_nonzero(np.diff(prior[:,2]) < -2)>1:
                continue
            dx,dy = float(u-a),float(v-b)
            yield dict(frame=int(k),x=float(a),y=float(b),dy=dy,
                       slope=round(dy/float(np.hypot(dx,dy)),3),
                       pixels_per_second=round(float(np.hypot(u-x,v-y))*fps/(end-start)),
                       incoming=prior[:,:3].tolist()+[[int(k),float(a),float(b)]],
                       outgoing=line, source='release')
            taken.add(int(k))
            break


def release_paths(events, lines, fps):
    """Find a compact, accelerating drop immediately before a low rising contact.

    Color and TrackNet can disagree before a serve. Only replace an approach
    when the independent path reaches this contact, starting with a slow fall.
    """
    from math import hypot
    from bisect import bisect_left, bisect_right

    arrivals = sorted(lines, key=lambda p: p[-1][0])
    ends = [p[-1][0] for p in arrivals]
    for event in events:
        if event['y'] < 130 or event['slope'] >= -.2 or event['dy'] > -12:
            continue
        t = event['frame']
        best = None
        for path in arrivals[bisect_left(ends, t-.10*fps):bisect_right(ends, t)]:
            k, x, y = path[-1]
            distance = hypot(x-event['x'], y-event['y'])
            if distance > 7 + 220*(t-k)/fps:
                continue
            points = [p for p in path[-12:] if t-p[0] <= .32*fps]
            if len(points) < 4 or k-points[0][0] < .16*fps:
                continue
            ts, xs, ys = np.asarray(points).T
            fall = ys[-1]-ys[0]
            if not 12 <= fall <= 65 or np.ptp(xs) > fall*1.1 or np.min(np.diff(ys)) < -2:
                continue
            # A shuttle arriving from the opposite court may also be descending.
            mid = len(points)//2
            initial = (ys[mid]-ys[0])/(ts[mid]-ts[0])
            final = (ys[-1]-ys[mid])/(ts[-1]-ts[mid])
            if final <= max(1.35*initial, 60/fps) or initial*fps > 125:
                continue
            if best is None or distance < best[0]:
                best = (distance, points)
        if best is not None:
            event['release_path'] = best[1]
            event['incoming'] = best[1]


def free_hand_release(path, frame, rate, poses, mid, pose_rate, racket, scale):
    """Confirm a drop from the non-racket wrist using distinct pose samples."""
    if len(path)<4 or not racket or racket['score']<.3 or racket['head_gap']>1.85:
        return False
    if racket['hand'] not in ('left','right') or abs(racket['delta_ms'])>50:
        return False
    other=15 if racket['hand']=='right' else 16
    supported=set()
    for t,x,y in path[:(len(path)+1)//2]:
        j=mid+round((t-frame)*pose_rate/rate)
        if not 0<=j<mid or poses[j] is None:continue
        wrist=poses[j][other]
        if wrist[2]>.5 and np.linalg.norm(wrist[:2]-[x,y])<.55*scale:
            supported.add(j)
    return len(supported)>=2


def interrupted_launches(drops, routes, points, fps):
    """Bridge a compact drop to a later arc only with two intervening observations."""
    from math import hypot
    from bisect import bisect_right

    starts=sorted(routes,key=lambda p:p[0][0])
    times=[p[0][0] for p in starts]
    for path in drops:
        t,x,y=path[-1]
        if y<130 or y-path[-5][2]<10:continue
        for arc in starts[bisect_right(times,t+.13*fps):bisect_right(times,t+.27*fps)]:
            k,u,v=arc[0]
            dx,dy=u-x,v-y
            length=hypot(dx,dy)
            speed=length*fps/(k-t)
            if not 160<speed<1400 or dy>-20 or dy/length>-.28:continue
            if (arc[3][1]-u)*dx+(arc[3][2]-v)*dy<=0:continue
            # Require a moving sequence along the exit, not a stationary yellow object.
            lo,hi=np.searchsorted(points[:,0],[t+1,k])
            support=[]
            for j,a,b,w,h,sat in points[lo:hi]:
                if sat<60 or w*h<8 or j-t>.15*fps:continue
                f=(j-t)/(k-t)
                if np.hypot(a-x-f*dx,b-y-f*dy)>max(10,.16*length):continue
                if support and (support[-1][0]==j or b>support[-1][2]-2):continue
                support.append((int(j),float(a),float(b)))
            if len(support)<2:continue
            event=dict(frame=t,x=x,y=y,dy=dy,slope=dy/length,pixels_per_second=round(speed),
                       incoming=path[-10:],outgoing=support+arc[:8],source='release-gap')
            release_paths([event],[path],fps)
            if 'release_path' in event:
                yield event
                break
