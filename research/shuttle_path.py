"""Use a 360-pixel-high reference view for all contact geometry."""
from math import hypot
import numpy as np

from research.flight import trajectories, turns
from research.service import release_events, release_paths, interrupted_launches, held_launch, earlier_hold


def trajectories_net(predictions,rate,cuts):
    """Remove isolated false detections. Keep fast turns and short dropouts."""
    cuts=set(map(int,cuts))
    path=[]
    gap=max(2,round(.13*rate))
    def accept(line):
        return (len(line)>=5 and max(np.ptp(np.asarray(line)[:,1:],axis=0))>12)
    for i,(x,y,score) in enumerate(predictions):
        if i in cuts or (path and i-path[-1][0]>gap):
            if accept(path):yield path
            path=[]
        if not np.isfinite((x,y,score)).all() or score<.38:continue
        if path:
            j,u,v=path[-1]
            if hypot(x-u,y-v) > 9+3250*(i-j)/rate:
                # Prefer a plausible continuation over a single remote peak.
                if i+1<len(predictions):
                    a,b,c=predictions[i+1]
                    if c>=.38 and hypot(a-u,b-v)<10+2450*(i+1-j)/rate:
                        continue
                if accept(path):yield path
                path=[]
        path.append((i,float(x),float(y)))
    if accept(path):yield path


def bends(line,rate):
    """Look for a sharp reversal or acceleration even within a continuous track."""
    n=max(2,round(.10*rate))
    for k in range(n,len(line)-2):
        t,x,y=line[k]
        j,a,b=line[k-n]
        l,c,d=line[min(k+n,len(line)-1)]
        if max(t-j,l-t)>.20*rate:continue
        if k+1<len(line):
            # Do not move a contact one sample early when the inbound path continues straight.
            f,u,v=line[k+1]
            if f==t+1 and hypot(u-x-(x-a)/(t-j),v-y-(y-b)/(t-j))<3.0:continue
        dx,dy=x-a,y-b
        ex,ey=c-x,d-y
        pre,post=hypot(dx,dy),hypot(ex,ey)
        if pre<6 or post<12:continue
        cos=(dx*ex+dy*ey)/(pre*post)
        v0,v1=pre*rate/(t-j),post*rate/(l-t)
        change=hypot(dx*rate/(t-j)-ex*rate/(l-t),dy*rate/(t-j)-ey*rate/(l-t))
        if change<155 or (cos>.48 and (v1<2.1*v0 or v1<320)):continue
        left,right=line[k-n:k+1],line[k:k+n+1]
        if any(sum(hypot(u[1]-v[1],u[2]-v[2]) for u,v in zip(part,part[1:]))>1.24*dist
               for part,dist in [(left,pre),(right,post)]):continue
        yield dict(frame=t,x=x,y=y,dy=ey,slope=ey/post,pixels_per_second=round(v1),
                   incoming=line[max(0,k-9):k+1],outgoing=line[k:k+10],
                   source='tracknet',strength=change*(1.25-cos))


def colour_bridges(lines,rate):
    """A fast departing shuttle can travel well beyond the last hand position in 2–4 frames."""
    starts=sorted(lines,key=lambda path:path[0][0])
    idx=np.array([p[0][0] for p in starts])
    for arrival in lines:
        t,x,y=arrival[-1]
        j,u,v=arrival[-4]
        if y-v<12 or (t-j)/rate>.2:continue
        for path in starts[np.searchsorted(idx,t+1):np.searchsorted(idx,t+.145*rate,side='right')]:
            k,a,b=path[0]
            l,c,d=path[3]
            speed=hypot(c-a,d-b)*rate/(l-k)
            if not 170<speed<2400 or b>y-4 or d>b-10 or (l-k)/rate>.2:continue
            # The start must project back close to the end of the incoming arc.
            dt=(k-t)/(l-k)
            if hypot(a-x-(c-a)*dt,b-y-(d-b)*dt)>14+speed*(k-t)/rate*.48:continue
            yield dict(frame=t,x=x,y=y,dy=d-y,slope=(d-y)/hypot(c-x,d-y),
                       pixels_per_second=round(speed),incoming=arrival[-10:],outgoing=path[:10],
                       source='colour-gap',strength=speed*1.1)


def interrupted_returns(paths, predictions, yellow, rate):
    """Rescue a faint contact between a long descent and a fast, rising return."""
    if not len(yellow):
        return
    # Independent color evidence is required inside the TrackNet gap.
    marks = yellow[(yellow[:,5] >= 60) & (yellow[:,3]*yellow[:,4] >= 8)]
    for line in paths:
        if len(line) < 7:
            continue
        j,u,v = line[-1]
        t = j+1
        if t+4 >= len(predictions) or v-line[-7][2] < 50:
            continue
        x,y,score = map(float,predictions[t])
        if not (.28 <= score < .38 and np.isfinite((x,y)).all() and y>v and y>145):
            continue
        i,a,b = line[-3]
        if hypot(x-u-(u-a)/(j-i), y-v-(v-b)/(j-i)) > 9:
            continue
        # Two consecutive, strong predictions must agree on the outgoing direction.
        for k in range(t+3,min(t+round(.21*rate)+1,len(predictions)-1)):
            p,q,s = map(float,predictions[k])
            r,z,w = map(float,predictions[k+1])
            dx,dy = p-x,q-y
            distance = hypot(dx,dy)
            if not (s>=.5 and w>=.5 and dy < -50 and z<q-4 and distance>0):
                continue
            if abs(dx*(z-q)-dy*(r-p)) > 7*distance:
                continue
            speed=distance*rate/(k-t)
            if not 300 < speed < 2500:
                continue
            lo,hi = np.searchsorted(marks[:,0],[t+1,k])
            middle = []
            for f,c,d,*_ in marks[lo:hi]:
                fraction=(f-t)/(k-t)
                projected=((c-x)*dx+(d-y)*dy)/(distance*distance)
                if (fraction-.08 <= projected <= min(.96,fraction+.24)
                        and abs((c-x)*dy-(d-y)*dx) < 12*distance):
                    middle.append((int(f),float(c),float(d)))
                    break
            if middle:
                yield dict(frame=t,x=x,y=y,dy=dy,slope=dy/distance,pixels_per_second=round(speed),
                           incoming=line[-9:]+[(t,x,y)],outgoing=middle+[(k,p,q),(k+1,r,z)],
                           source='return-gap',strength=speed)
                break


def colour_contact(event,yellow):
    """Look for a single yellow observation in a one-sample gap at a low turn."""
    before,after=event['incoming'],event['outgoing']
    if (event['source']!='tracknet' or len(before)<4 or len(after)<4
            or event['slope']>-.45 or not len(yellow)):return None
    t,x,y=before[-1]
    if t!=event['frame'] or after[1][0]!=t+2 or y-before[-4][2]<6:return None
    # Require continuity with the inbound motion and the next two exit samples.
    n,a,b=before[-4]
    if not 0<t-n<=5:return None
    expected=np.array([x,y])+np.array([x-a,y-b])/(t-n)
    exit_step=np.subtract(after[2][1:],after[1][1:])
    lo,hi=np.searchsorted(yellow[:,0],[t+1,t+2])
    points=[]
    for _,u,v,w,h,sat in yellow[lo:hi]:
        if sat<65 or w*h<6 or v<y or np.linalg.norm(expected-[u,v])>7:continue
        step=np.subtract(after[1][1:],[u,v])
        length=np.linalg.norm(step)*np.linalg.norm(exit_step)
        if length>0 and step@exit_step>.90*length:
            points.append([float(u),float(v)])
    return points[0] if len(points)==1 else None


def follow_colour(predictions, lines, rate, cuts):
    """Bridge a brief tracker switch using one continuously observed yellow arc."""
    fixed=predictions.copy()
    changed=set()
    for line in lines:
        if len(line)<6:continue
        frames=np.asarray([p[0] for p in line],int)
        xy=np.asarray([p[1:] for p in line])
        peaks=predictions[frames]
        gap=np.linalg.norm(peaks[:,:2]-xy,axis=1)
        agree=(gap<=7)&(peaks[:,2]>=.38)
        good=np.flatnonzero(agree)
        for a,b in zip(good,good[1:]):
            if b-a<3 or b-a-1>.32*rate or a==0 or b+1>=len(line):continue
            if not (agree[a-1] and agree[b+1]):continue
            start,end=frames[a],frames[b]
            if (end-start!=b-a or any(start<=c<=end for c in cuts)
                    or any(i in changed for i in range(start+1,end))):continue
            wrong=gap[a+1:b]
            conf=peaks[a+1:b,2]
            if np.any(conf>.75) or np.any((conf>=.38)&(wrong<22)):continue
            # Require a real jump away from and back to the flight. Ordinary
            # dropouts and fast turns have separate recovery logic.
            if not np.any((wrong>30)&(conf>=.38)):continue
            v=np.diff(xy[a:b+1],axis=0)
            if np.linalg.norm(np.diff(v,axis=0),axis=1).max()>5:continue
            if np.linalg.norm(xy[b]-xy[a])<10:continue
            fixed[start+1:end,:2]=xy[a+1:b]
            fixed[start+1:end,2]=.38
            changed.update(range(start+1,end))
    return fixed,changed


def corroborated_gap(event, predictions):
    """Require agreement at three samples on each side of a short colour gap."""
    if event['source']!='colour-gap':return False
    before,after=event['incoming'][-3:],event['outgoing'][:3]
    if len(before)!=3 or len(after)!=3 or not 2<=after[0][0]-before[-1][0]<=4:return False
    for t,x,y in before+after:
        u,v,confidence=predictions[t]
        if not (confidence>=.45 and hypot(x-u,y-v)<7):return False
    # An unrelated peak in the gap creates a stronger but false acceleration
    # a few frames later. Never promote the gap over a plausible track.
    start,x,y=before[-1]
    end,a,b=after[0]
    for t in range(start+1,end):
        f=(t-start)/(end-start)
        u,v,confidence=predictions[t]
        if not (.38<=confidence<.75 and hypot(u-x-f*(a-x),v-y-f*(b-y))>55):return False
    return True


def candidates(predictions,rate,cuts,yellow,*,recovered=None):
    drops=list(trajectories(yellow,rate,min_distance=15))
    yellow_lines=[p for p in drops if hypot(p[-1][1]-p[0][1],p[-1][2]-p[0][2])>=25]
    tracked,bridged=follow_colour(predictions,yellow_lines,rate,cuts)
    gaps=list(colour_bridges(yellow_lines,rate))
    for event in gaps:
        if not corroborated_gap(event,predictions):continue
        start,end=event['frame'],event['outgoing'][0][0]
        if any(start<=cut<=end for cut in cuts):continue
        # Leave unobserved samples missing. The next arc can then reconnect
        # without the stationary background peak creating a second contact.
        tracked[start+1:end,2]=0
    if recovered is not None:recovered.update(bridged)
    paths=list(trajectories_net(tracked,rate,cuts))
    events=[e for path in paths for e in bends(path,rate)]
    # Gaps around the racket may split an otherwise well-supported return.
    for e in turns(paths,rate):
        events.append(dict(e,source='tracknet-gap'))
    for path in paths:
        t,x,y=path[0]
        j,a,b=path[min(len(path)-1,max(3,round(.14*rate)))]
        # A rising track starting low is only a possible launch, never proof of a serve.
        if y>142 and y-b>16 and (j-t)/rate<.26:
            events.append(dict(frame=t,x=x,y=y,dy=b-y,slope=(b-y)/hypot(a-x,b-y),
                               pixels_per_second=round(hypot(a-x,b-y)*rate/(j-t)),
                               incoming=[],outgoing=path[:10],source='launch'))
    linked=turns(yellow_lines,rate)
    events.extend(dict(e,source='colour') for e in linked)
    events.extend(gaps)
    events.extend(release_events(yellow,yellow_lines,linked,rate))
    release_paths(events,yellow_lines,rate)
    events.extend(interrupted_launches(drops,yellow_lines,yellow,rate))
    # Fill only missing contacts, preserving the original turn when present.
    for e in interrupted_returns(paths,predictions,yellow,rate):
        if all(abs(e['frame']-a['frame'])>=.20*rate for a in events):
            events.append(e)
    for path in paths:
        held=held_launch(path,yellow,rate)
        # One isolated peak can be joined to a server's hands across a gap.
        # Retry only when the next two samples lead into a continuous rise.
        if (not held and len(path)>=7 and path[1][0]-path[0][0]>=max(3,.1*rate)
                and path[3][0]-path[1][0]==2 and path[3][2]<path[2][2]
                and hypot(path[1][1]-path[0][1],path[1][2]-path[0][2])>40):
            held=earlier_hold(path[3:13],yellow,rate,after_gap=True)
            if held and hypot(held['x']-path[2][1],held['y']-path[2][2])>8:
                held=None
        if not held:continue
        nearby=[e for e in events if abs(held['frame']-e['frame'])<.20*rate]
        if not nearby:
            events.append(held)
        for e in nearby:
            if e['source']=='launch' and e['frame']==held['frame']:
                e['held_path']=held['held_path']
            # A sharp acceleration from rest can look like a reversal one
            # sample later. Never replace a moving approach or a release.
            if (len(nearby)==1 and e['source']=='tracknet' and not e.get('release_path')
                    and e['frame']==held['frame']+1 and len(e['incoming'])>=5
                    and e['incoming'][-2:]==held['outgoing'][:2]
                    and all(hypot(x-held['x'],y-held['y'])<4 for _,x,y in e['incoming'][:-1])):
                e.clear()
                e.update(held)
    # Correct only a bare launch. Never displace a measured turn or drop.
    for e in events:
        if e['source']!='launch' or e.get('held_path') or e.get('release_path'):continue
        held=earlier_hold(e['outgoing'],yellow,rate)
        if held and all(a is e or abs(a['frame']-held['frame'])>=.20*rate for a in events):
            e.update(held)
    # Keep one contact within a short burst. Do not pair trajectories across cuts.
    keep=[]
    unavailable=set()
    pad=int(np.ceil(.20*rate))-1
    # A visible drop followed by a rising arc takes precedence over a bend
    # produced when the tracker starts following that same arc after contact.
    def rank(e):
        return (e['source']=='release', e.get('strength',e['pixels_per_second']))
    for e in sorted(events,key=rank,reverse=True):
        t=e['frame']
        if any(abs(t-c)<.38*rate for c in cuts) or t in unavailable:
            continue
        if t<.72*rate or t+.72*rate>=len(predictions):continue
        unavailable.update(range(t-pad,t+pad+1))
        # Long games may contain many contacts in the same flight.
        e['incoming']=e['incoming'][-12:]
        e['outgoing']=e['outgoing'][:12]
        point=colour_contact(e,yellow)
        if point is not None:e['colour_contact']=point
        keep.append(e)
    return paths,yellow_lines,sorted(keep,key=lambda e:e['frame'])


def dense_path(paths,rate):
    """Fill one or two missing samples for display, never across abrupt jumps."""
    out={}
    for line in paths:
        for i,x,y in line:out[i]=(x,y,False)
        for (i,x,y),(j,a,b) in zip(line,line[1:]):
            if 1<j-i<=3 and (j-i)/rate<=.11 and hypot(a-x,b-y)<65:
                for t in range(i+1,j):
                    f=(t-i)/(j-i)
                    out[t]=(x+f*(a-x),y+f*(b-y),True)
    return out
