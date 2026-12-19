"""Link court players and rackets on the stabilized portrait clock."""
import numpy as np
from scipy.optimize import linear_sum_assignment

SLOTS=('F1','F2','N1','N2')


def players(batch,net,near,offset):
    """Deduplicate overlapping crops and estimate depth from feet and torso."""
    x,y,r,b=net
    center=np.array([(x+r)*.5,(y+b)*.5])+offset
    seen=[]
    for row in sorted(batch,key=lambda a:-a[8:].reshape(33,3)[[11,12,23,24],2].mean()):
        pose=row[8:].reshape(33,3)
        pos=row[2:4]
        scale=row[4]
        u,v=pos-center
        along=u*(1 if near=='left' else -1)/(r-x)
        feet=pose[27:29,1].mean()-center[1]-u*(b-y)/(r-x)
        if not -130<v<85 or not 12<feet<207 or along>.79:continue
        if scale<.052*(r-x) or feet-v<.68*scale:continue
        if any(np.linalg.norm(d['pos']-pos)<max(14,.72*scale) for d in seen):continue
        depth=.88*(scale-.106*(r-x))/10+.42*(feet-73)/21-1.4*along
        seen.append(dict(pos=pos,pose=pose,scale=scale,shirt=row[5:8],depth=depth,
                         stable=pos-offset))
    return sorted(seen,key=lambda a:a['pos'][0])


def cost(history,d,k,near):
    depth=d['depth']*(1 if near else -1)
    if not history:return 1.76-min(depth,2)*.2 if depth>-.12 else 8.
    t,last=history[-1]
    elapsed=(k-t)/30
    predicted=last['stable'].copy()
    if len(history)>1:
        j,old=history[-2]
        predicted+=(last['stable']-old['stable'])*min(k-t,4)/(t-j)
    gap=np.linalg.norm(predicted-d['stable'])/max(20,last['scale'])
    reference=np.median([a['shirt'] for _,a in history[-10:]],axis=0)
    color=np.linalg.norm(reference-d['shirt'])/86.
    if len(history)>=3 and color>1.42:return 8.
    size=abs(np.log(last['scale']/d['scale']))
    if elapsed<.55 and gap>1.1+6*elapsed:return 8.
    if elapsed>.55 and depth<-.25:return 8.
    return gap/(1+4*elapsed)+.59*color+.75*size+.97*max(0,-depth)


def rackets(batch,detections):
    """Require grip support from a visible wrist. Collapse duplicate view detections."""
    kept=[]
    for row in sorted(batch,key=lambda v:-v[2]):
        if row[2]<.18:continue
        if any(np.linalg.norm(row[5:7]-a[5:7])<10 and
               np.linalg.norm(row[7:9]-a[7:9])<14 for a in kept):continue
        kept.append(row)
    if not kept or not detections:return
    distance=np.full((len(detections),len(kept)),10.)
    for i,d in enumerate(detections):
        wrists=d['pose'][15:17]
        wrists=wrists[wrists[:,2]>.4,:2]
        if not len(wrists):continue
        for j,r in enumerate(kept):
            if not .26<r[4]/d['scale']<2.2:continue
            gap=min(np.linalg.norm(wrists-r[5:7],axis=1))/d['scale']
            if gap<.65:distance[i,j]=gap+.26*(1-r[2])
    for i,j in zip(*linear_sum_assignment(distance)):
        if distance[i,j]<1:
            detections[i]['racket']=kept[j]


def link(scan,motion,net,near,wide=False):
    """Up to two tracks per side. Leave occluded players absent."""
    people,tools=scan['person'],scan['racket']
    offsets=motion['offsets']
    if wide:
        people,tools=people[people[:,1]==0],tools[tools[:,1]==0]
    history={key:[] for key in SLOTS}
    frames={}
    for k in range(0,len(offsets),int(scan['step'])):
        obs=players(people[people[:,0]==k],net,near,offsets[k])
        matrix=np.array([[cost(history[key],d,k,key[0]=='N') for d in obs]+[2.12]*4
                         for key in SLOTS])
        assigned={}
        for i,j in zip(*linear_sum_assignment(matrix)):
            if j>=len(obs):continue
            key=SLOTS[i]
            assigned[key]=obs[j]
            history[key].append((k,obs[j]))
        rackets(tools[tools[:,0]==k],list(assigned.values()))
        frames[k]=assigned
    return frames

def expand(tracks,dense,motion,net,near):
    """Associate 30 Hz detections to the nearby stable IDs, without inventing a pose."""
    offsets=motion['offsets']
    people,tools=dense['person'],dense['racket']
    result=tracks.copy()
    for k in np.union1d(people[:,0],tools[:,0]).astype(int):
        if k in tracks:
            found=tracks[k]
        else:
            det=players(people[people[:,0]==k],net,near,offsets[k])
            neighbors=[(t,d) for t in range(k-3,k+4) for d in [tracks.get(t,{})] if d]
            costs=np.full((4,len(det)),10.)
            for i,key in enumerate(SLOTS):
                for t,prev in neighbors:
                    if key not in prev:continue
                    a=prev[key]
                    for j,b in enumerate(det):
                        shift=np.linalg.norm(a['stable']-b['stable'])/max(18,a['scale'])
                        color=np.linalg.norm(a['shirt']-b['shirt'])/108
                        costs[i,j]=min(costs[i,j],shift+color+.09*abs(t-k))
            found={SLOTS[i]:det[j] for i,j in zip(*linear_sum_assignment(costs)) if costs[i,j]<1.65}
        result[k]={key:d.copy() for key,d in found.items()}
        rackets(tools[tools[:,0]==k],list(result[k].values()))
    return result

