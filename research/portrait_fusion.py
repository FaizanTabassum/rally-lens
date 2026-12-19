"""Fuse player and shuttle evidence. Keep inferred exchanges explicitly reviewable."""
import numpy as np

from research.portrait_fit import arcs, keep, prepare, propose
from research.portrait_tracks import link, expand


def screen(xy,net,near,offset):
    x,y,r,b=net
    u=xy[0]*(1 if near=='left' else -1)+(x+r)/2
    return np.array([u,xy[1]+y+(u-x)*(b-y)/(r-x)])+offset


def reconstruct(xy,flights):
    """Interpolate small gaps inside one flight only, preserving the raw mask."""
    path=np.full_like(xy,np.nan)
    observed=np.zeros(len(path),bool)
    for ids,_ in flights:
        path[ids]=xy[ids]
        observed[ids]=True
        for a,b in zip(ids,ids[1:]):
            if not 1<b-a<=6:continue
            if np.linalg.norm(xy[b]-xy[a])>42*(b-a):continue
            for k in range(a+1,b):
                f=(k-a)/(b-a)
                path[k]=(1-f)*xy[a]+f*xy[b]
    return path,observed


def owner(tracks,k,side,point,offsets):
    """Choose a hitter only with local support. Player IDs restart with each clip."""
    options={}
    for t in range(max(0,k-4),min(k+5,len(offsets))):
        for key,d in tracks.get(t,{}).items():
            if not key.startswith(side[0].upper()):continue
            p=point+offsets[t]-offsets[k]
            size=max(18,d['scale'])
            torso=np.linalg.norm(d['pos']-p)/size
            if torso>3.55:continue
            cost=.56+.44*torso
            basis='torso'
            for wrist in d['pose'][15:17]:
                gap=np.linalg.norm(wrist[:2]-p)/size
                if wrist[2]>.5 and gap<1.85 and .24+.53*gap<cost:
                    cost,basis=.24+.53*gap,'wrist'
            if 'racket' in d:
                r=d['racket']
                gap=np.linalg.norm(r[7:]-p)/max(4,r[3])
                if gap<=3.25 and .11*gap<cost:
                    cost,basis=.11*gap,'racket'
            value=cost+.055*abs(k-t)
            if key not in options or value<options[key][0]:
                options[key]=(value,basis)
    if not options:return None,'unresolved'
    ranked=sorted(options,key=lambda x:options[x][0])
    first=ranked[0]
    cost,basis=options[first]
    if basis=='torso' or cost>1.54 or (len(ranked)>1 and options[ranked[1]][0]-cost<.13):
        return None,'unresolved'
    return first,basis


def swing(tracks,k,player,offsets):
    """Report measured racket-head direction in image space only."""
    if not player:return None
    seen=[]
    for j in range(max(0,k-6),min(k+7,len(offsets))):
        d=tracks.get(j,{}).get(player)
        if d is not None and 'racket' in d:
            seen.append((j,d['racket'][7:]-offsets[j]))
    if len(seen)<2 or seen[0][0]>k or seen[-1][0]<k:return None
    a,u=max((s for s in seen if s[0]<=k),key=lambda v:v[0])
    b,v=min((s for s in seen if s[0]>=k),key=lambda v:v[0])
    if a==b:
        a,u=seen[0]
        b,v=seen[-1]
    if b-a>9 or not 9<np.linalg.norm(v-u)<33*(b-a):return None
    dx,dy=v-u
    return ('right' if dx>0 else 'left') if abs(dx)>abs(dy) else ('down' if dy>0 else 'up')


def hidden_returns(xy,flights,events):
    """Look for missing strokes between two supported shots from the same side."""
    for a,b in zip(events,events[1:]):
        if a['side']!=b['side'] or not 23<=b['frame']-a['frame']<=83:continue
        sign=1 if a['side']=='near' else -1
        incoming=[p for p,s in flights if s==sign and a['start']<=p[0]<b['start']
                  and p[-1]<=b['frame']-10]
        if not incoming:continue
        last=incoming[-1]
        end=last[-1]
        point=xy[end]
        elapsed=b['frame']-end
        if not 12<=elapsed<=39 or point[0]*sign<36 or point[1]>58:continue
        if (point[0]-xy[b['start'],0])*sign<30:continue
        if point[1]-xy[last[-5],1]<5:continue
        k=end+1
        shot='drop' if point[1]<-25 else 'net' if xy[b['start'],1]>0 else 'push'
        yield dict(frame=int(k),seconds=float(k/30),side='far' if sign==1 else 'near',
                   shot=shot,source='flight gap',anchor=int(end),review=True)


def releases(xy,tracks,offsets,net,near,events):
    """Recover almost vertical serves using a quiet setup, a wrist and a falling tail."""
    last=-30
    for k in range(12,len(xy)-20):
        if k-last<22 or any(abs(e['frame']-k)<19 for e in events):continue
        run=xy[k:k+5]
        if not np.isfinite(run).all() or not 8<=run[0,1]<=60:continue
        if np.ptp(run[:,0])>16 or run[0,1]-run[-1,1]<16 or np.max(np.diff(run[:,1]))>1:continue
        if np.any(xy[max(0,k-25):k,1]<-10):continue
        tail=xy[k+7:k+27]
        close=tail[np.abs(tail[:,0]-run[-1,0])<36]
        if len(close)<4 or np.min(close[:,1])>1 or close[-1,1]-close[0,1]<14:continue
        t=3*round(k/3)
        p=screen(run[0],net,near,offsets[t])
        candidates=[]
        for key,d in tracks.get(t,{}).items():
            gap=min((np.linalg.norm(w[:2]-p)/d['scale'] for w in d['pose'][15:17]
                     if w[2]>.5),default=5.)
            if gap<.65:candidates.append((gap,key))
        if len(candidates)!=1:continue
        key=candidates[0][1]
        last=k
        yield dict(frame=k,seconds=k/30,side='near' if key[0]=='N' else 'far',
                   shot='short serve',source='wrist release',anchor=k,review=True)


def analyze(motion,scan,net,near,package,dense=None):
    d=prepare(motion,net,near)
    xy=d['xy']
    offsets=motion['offsets']
    flights=arcs(xy,d['q'])
    path,observed=reconstruct(xy,flights)
    tracks=link(scan,motion,net,near)
    events=keep(propose(d,package['models'],package['shared']),package['threshold'])
    for e in events:
        ids=next(ids for ids,_ in flights if ids[0]==e['start'] and ids[-1]==e['end'])
        initial=ids[:5]
        dx,dy=np.median(np.diff(xy[initial],axis=0)/np.diff(initial)[:,None],axis=0)
        # A flat fast return from tape height can briefly rise after contact.
        if (e['shot']=='lift' and abs(xy[ids[0],1])<20 and abs(dx)>12
                and abs(dy)<.55*abs(dx) and xy[ids,1].min()>-90):
            e.update(shot='drive',prior_shot='lift')
            e.pop('shot_score',None)
        e.update(anchor=e['start'],source='flight',review=False)
    extra=list(hidden_returns(xy,flights,events))+list(releases(xy,tracks,offsets,net,near,events))
    result=sorted(events+extra,key=lambda v:v['frame'])
    if dense is not None:
        tracks=expand(tracks,dense,motion,net,near)
    for e in result:
        k=e['frame']
        a=e['anchor']
        pos=xy[a].copy()
        if np.isfinite(path[k]).all():
            pos=path[k]
        elif a>k:
            before=np.flatnonzero(observed[:k])
            if len(before)>=2 and k-before[-1]<=min(6,a-k):
                j,h=before[-2:]
                v=(path[h]-path[j])/(h-j)
                if np.linalg.norm(v)<24:pos=path[h]+v*min(k-h,3)
            else:
                following=np.flatnonzero(observed[a:a+6])+a
                if len(following)>=2:
                    j,h=following[:2]
                    v=(path[h]-path[j])/(h-j)
                    pos-=v*min(a-k,3)
        point=screen(pos,net,near,offsets[k])
        player,basis=owner(tracks,k,e['side'],point,offsets)
        e.update(player=player,basis=basis,swing=swing(tracks,k,player,offsets))
    return result,tracks,path,observed

