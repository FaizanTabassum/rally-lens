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
        lo,hi = np.searchsorted(frames,[start-.25*fps,start])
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
