"""Use a 360-pixel-high reference view for all contact geometry."""
from math import hypot
import numpy as np

from research.flight import trajectories, turns
from research.service import release_events, release_paths, interrupted_launches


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


def candidates(predictions,rate,cuts,yellow):
    paths=list(trajectories_net(predictions,rate,cuts))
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
    drops=list(trajectories(yellow,rate,min_distance=15))
    yellow_lines=[p for p in drops if hypot(p[-1][1]-p[0][1],p[-1][2]-p[0][2])>=25]
    linked=turns(yellow_lines,rate)
    events.extend(dict(e,source='colour') for e in linked)
    events.extend(colour_bridges(yellow_lines,rate))
    events.extend(release_events(yellow,yellow_lines,linked,rate))
    release_paths(events,yellow_lines,rate)
    events.extend(interrupted_launches(drops,yellow_lines,yellow,rate))
    # Fill only missing contacts, preserving the original turn when present.
    for e in interrupted_returns(paths,predictions,yellow,rate):
        if all(abs(e['frame']-a['frame'])>=.20*rate for a in events):
            events.append(e)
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
