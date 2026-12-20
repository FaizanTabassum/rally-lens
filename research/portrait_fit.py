"""Local 30 Hz side-view doubles experiment. Net endpoints are in frame zero."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.ndimage import maximum_filter1d
from sklearn.ensemble import ExtraTreesClassifier
from research.match_contacts import fit, score
from research.red_flight import vote

FPS=30


def track(scan,net,near):
    """Accept motion only where adjacent detections support a continuous flight."""
    x0,y0,x1,y1=net
    if near not in ('left','right') or x0>=x1:
        raise ValueError('Specify net left to right and near side of image')
    offsets=scan['offsets']
    pts=scan['points']
    t=pts[:,0].astype(int)
    xy=pts[:,1:3]-offsets[t]
    xy[:,1]-=y0+(xy[:,0]-x0)*(y1-y0)/(x1-x0)
    xy[:,0]=(xy[:,0]-(x1+x0)/2)*(1 if near=='left' else -1)
    chroma=pts[:,5]*.65+pts[:,6]*.35
    valid=(xy[:,1]<78)&(pts[:,3]>=15)&((xy[:,1]<32)|(chroma>=12))
    xy,t,q=xy[valid],t[valid],pts[valid,3]
    q=q*np.clip(.52+chroma[valid]/34,.45,1.55)
    q[xy[:,1]>48]*=.68
    by_frame=[[] for _ in offsets]
    for i,k in enumerate(t):
        by_frame[k].append(i)
    support=np.zeros(len(t))
    for i,k in enumerate(t):
        for gap in (1,2,3):
            for j in by_frame[k+gap] if k+gap<len(offsets) else ():
                v=(xy[j]-xy[i])/gap
                speed=np.hypot(*v)
                if speed<1.2 or speed>86:continue
                for step in (1,2):
                    if t[j]+step>=len(offsets):continue
                    for h in by_frame[t[j]+step]:
                        u=(xy[h]-xy[j])/step
                        error=np.hypot(*(u-v))
                        if error>3+.35*speed:continue
                        s=(q[i]+q[j]+q[h])/(3+error*.45+.42*(gap+step-2))
                        for r in (i,j,h):
                            support[r]=max(support[r],s)
    trail=np.full((len(offsets),2),np.nan)
    quality=np.zeros(len(offsets))
    for i,k in enumerate(t):
        signal=.72*support[i]+.28*q[i]
        if signal>max(quality[k],20) and support[i]>9:
            trail[k],quality[k]=xy[i],signal
    return trail,quality


def geometry(xy,quality,audio):
    """Fit incoming/outgoing segments independently, retaining gaps as evidence."""
    f={}
    norm=lambda x: np.linalg.norm(x,axis=1)
    for width in (5,10):
        t=np.arange(1,width+1)
        a,u,e,l=fit(xy,-t)
        b,v,h,r=fit(xy,t)
        pos=np.where((l<2)[:,None],b,np.where((r<2)[:,None],a,(a+b)/2))
        speed,approach=norm(v),norm(u)
        valid=(l>=2)&(r>=2)
        jump=norm(v-u)
        cosine=(u*v).sum(1)/np.maximum(.1,speed*approach)
        confidence=valid/(1+(e+h)/6+norm(a-b)/25)
        for key,val in dict(pre=l,post=r,approach=approach,speed=speed,
                dx=v[:,0],dy=v[:,1],vx=u[:,0],vy=u[:,1],x=pos[:,0],y=pos[:,1],
                turn=cosine,jump=jump,left_error=e,right_error=h,separation=norm(a-b),
                reversal=confidence*jump*(1-cosine),thrust=confidence*jump,
                departure=speed/(1+h)*(r/width),arrival=approach/(1+e)*(l/width),
                horizontal_change=abs(v[:,0]-u[:,0]),vertical_change=u[:,1]-v[:,1],
                outward=abs(v[:,0]),reversed=(v[:,0]*u[:,0]<0)*jump).items():
            f[key+str(width)]=val
    for label,sign in [('in',-1),('out',1)]:
        for width in [9,21]:
            ids=np.arange(len(xy))[:,None]+sign*np.arange(1,width+1)
            ok=(ids>=0)&(ids<len(xy))
            ids=ids.clip(0,len(xy)-1)
            path=np.where(ok[:,:,None],xy[ids],np.nan)
            for key,val in dict(visible=np.isfinite(path[:,:,0]).sum(1),
                    air=(path[:,:,1]<-4).sum(1),deep=(path[:,:,1]<-50).sum(1),
                    strength=(quality[ids]*ok).mean(1),
                    height=np.max(np.nan_to_num(-path[:,:,1],nan=-90.),axis=1)).items():
                f[label+key+str(width)]=val
    for size in (3,7):
        f['audio'+str(size)]=maximum_filter1d(audio[:,1:].mean(1),size)
    return f

def arcs(xy,q):
    """Longest consistent flight first. An arc can bridge short tracking gaps."""
    ids=np.flatnonzero(np.isfinite(xy[:,0]))
    found=[]
    for index,i in enumerate(ids):
        for sign in (-1,1):
            path=[i]
            velocity=None
            for k in ids[index+1:index+63]:
                if k>i+62:break
                dt=k-path[-1]
                if dt>6:break
                v=(xy[k]-xy[path[-1]])/dt
                if sign*v[0]<.16 or np.hypot(*v)>64:continue
                if velocity is not None:
                    if dt>1 and abs(v[1])<2 and abs(velocity[1])>5:continue
                    if dt>=4 and min(q[path[-2:]])>2*max(q[k],1):continue
                    speed=np.hypot(*velocity)
                    if np.hypot(*(velocity-v))>4+dt+speed*.55:continue
                    if v[1]-velocity[1]<-4-.32*speed:continue
                    if abs(v[0])-abs(velocity[0])>5+speed*.4:continue
                path.append(k)
                velocity=v
            if len(path)<4:continue
            a=xy[path]
            dx=abs(a[-1,0]-a[0,0])
            dy=np.ptp(a[:,1])
            if (a[-1,0]-a[0,0])*sign<3 or dx+dy<25:continue
            weight=(np.minimum(q[path],150)/120+.7).sum()+min(15,dx/20)
            found.append((weight,path,sign))
    selected=[]
    for _,path,sign in sorted(found,reverse=True):
        for other,_ in selected:
            if path[0]>=other[-1] or path[-1]<=other[0]:continue
            if path[0]<other[0]:
                path=[j for j in path if j<=other[0]]
            else:
                path=[j for j in path if j>=other[-1]]
            if not path:break
        if len(path)>=4 and (xy[path[-1],0]-xy[path[0],0])*sign>=3:
            # Trim a slow preparation before a sharp release.
            speed=np.linalg.norm(np.diff(xy[path],axis=0),axis=1)/np.diff(path)
            for j in range(5,len(speed)-3):
                if np.median(speed[j:j+3])>8 and np.median(speed[j-5:j])<4:
                    path=path[j:]
                    break
            selected.append((path,sign))
    joined=[]
    for path,sign in sorted(selected):
        if joined and sign==joined[-1][1]:
            last=joined[-1][0][-1]
            dt=path[0]-last
            step=xy[path[0]]-xy[last]
            if 0<dt<=11 and step[0]*sign>=-4 and (min(xy[path,1])>0 or xy[last,1]<0 or abs(step[1])>12) and np.linalg.norm(step)<26*(dt+1):
                joined[-1][0].extend(j for j in path if j>last)
                continue
        joined.append((path,sign))
    return [(p,s) for p,s in joined if len(p)>=5 and np.mean(q[p])>=32
            and xy[p,1].min()<=14 and np.ptp(xy[p,0])>=6]



def prepare(scan,net,near):
    xy,quality=track(scan,net,near)
    f=geometry(xy,quality,scan['audio'])
    x=np.column_stack(list(f.values()))
    return dict(xy=xy,q=quality,x=x,f=f)


def train(data,marks):
    xs,ys,hit,types=[],[],[],[]
    for name,d in data.items():
        if marks[name]['split']!='train':
            raise ValueError('Training on reserved footage')
        labels=marks[name]['events']
        frames=np.arange(len(d['x']))
        dist=abs(frames[:,None]-[e[0] for e in labels]).min(1)
        keep=(dist<=1)|(dist>=5)
        xs.extend(d['x'][keep])
        ys.extend(dist[keep]<=1)
        for k,s,_,shot,*_ in labels:
            a=d['x'][abs(frames-k)<=1]
            hit.extend(a)
            types.extend([shot]*len(a))
    def forest(x,y,leaf):
        return ExtraTreesClassifier(n_estimators=200,random_state=19,min_samples_leaf=leaf,
                class_weight='balanced',n_jobs=1).fit(x,y)
    return forest(xs,ys,3),forest(hit,types,1)



def propose(d,models,shared):
    classifier,stroke=models
    xy,q=d['xy'],d['q']
    p=classifier.predict_proba(d['x'])[:,1]
    flights=arcs(xy,q)
    out=[]
    for i,(path,sign) in enumerate(flights):
        start,end=path[0],path[-1]
        before=[a for a,s in flights[:i] if s!=sign and start-a[-1]<=15]
        after=[a for a,s in flights[i+1:] if s!=sign and a[0]-end<=15]
        prev=before[-1] if before else []
        pts=xy[path]
        dx,dy=np.abs(pts[-1]-pts[0])
        top=pts[:,1].min()
        strength=np.mean(q[path])
        # Short interruptions or motion entirely below tape are often pickups.
        if strength<39 or (top>0 and not prev):continue
        if prev and xy[prev,1].min()>0 and start-prev[-1]<5:continue
        if not prev and top>=-10 and dy>25 and not after:continue
        if not prev and not after and (top>=1 or dx<42):continue
        if abs(pts[0,0])>325:continue
        if not prev and not i and top<0 and pts[0,1]<-30:continue
        if not prev and not after and (pts[0,0]*sign>10 or pts[0,1]<-24):continue
        if prev and xy[prev[0],1]<-60 and pts[-1,0]*sign<-25:continue
        if prev and abs(xy[prev[0],0])>350 and pts[-1,0]*sign < -25:continue
        if dx<30 and abs(dy)<20 and top>=0:continue
        if prev:
            low=max(0,min(start-2,prev[-1]-2),start-9)
            centre=(start+prev[-1])/2
        else:
            low=max(0,start-4)
            centre=start
        ids=np.arange(low,min(len(p),start+3))
        k=ids[np.argmax(p[ids]-.045*abs(ids-centre))]

        confidence=.44*p[k]+.15*min(1,dx/90)+.09*min(1,len(path)/12)+.08*min(1,strength/125)
        confidence+=.16*bool(prev)+.12*bool(after)
        if not prev and pts[0,1]<-30 and not after:confidence-=.12
        if after and len(path)>=8:confidence+=.055
        if not prev and start<=2 and pts[0,1]<5:confidence-=.2
        # A high first sighting after a gap is already some way into the shot.
        if prev and start-prev[-1]>=6:
            k=round(.35*k+.65*(prev[-1]+(start-prev[-1])*.38))
        elif not prev and pts[0,1]<-20 and after and i:
            gap=start-flights[i-1][0][-1]
            k=max(0,k-round(min(6,gap*.25)))
        confidence=min(confidence,1.)
        side='near' if sign>0 else 'far'
        shot,belief=classify(d,k,prev,path,stroke,shared)
        out.append(dict(frame=int(k),seconds=float(k/FPS),score=round(float(confidence),4),
            side=side,shot=shot,shot_score=round(float(belief),4),start=int(start),end=int(end)))
    return out


def classify(d,k,prev,path,stroke,shared):
    xy=d['xy']
    pts=xy[path]
    delta=pts-pts[0]
    rise=-delta[:,1].min()
    speed=np.median(np.diff(pts[:6],axis=0)/np.diff(path[:6])[:,None],axis=0)*FPS
    vx,vy=speed
    total=np.hypot(*speed)
    arrival=np.linalg.norm(np.ptp(xy[prev[-15:]],axis=0)) if prev else 0.
    features=dict(contact=-pts[0,1],clearance=-pts[:,1].min(),rise=rise,fall=delta[:,1].max(),
                  horizontal=abs(vx),vertical=vy,speed=total,slope=vy/max(total,1),
                  travel=abs(delta[-1,0]),duration=(path[-1]-path[0])/FPS,arrival=arrival)
    shared_vote=vote(dict(features={},flight=features),shared)
    scores={}
    for name,v in shared_vote.items():
        name={'Net Shot':'net','Serve':'short serve'}.get(name,name.lower())
        scores[name]=.38*v
    local=stroke.predict_proba(d['x'][max(0,k-1):k+2]).mean(axis=0)
    for name,v in zip(stroke.classes_,local):
        scores[str(name)]=scores.get(name,0)+.62*v
    gap=path[0]-prev[-1] if prev else 0
    incoming_y=xy[prev[-1],1] if prev else None
    recent=np.any(xy[max(0,k-45):max(0,k-12),1]<-25)
    if not prev and not recent and pts[0,1]>-15 and vy<0:
        cue='flick serve' if rise>100 else 'short serve'
    elif gap>=5 and incoming_y>-40 and pts[0,1]<-25:cue='lift'
    elif gap>=3 and incoming_y<-40 and pts[:,1].min()<-100 and pts[-1,1]<-38:cue='clear'
    elif not prev and recent and pts[0,1]<-20 and pts[-1,1]>-6:cue='drop'
    elif rise>86 and pts[0,1]>=-32:cue='lift'
    elif rise>60 and pts[0,1]>22:cue='push'
    elif rise>60 and pts[0,1]>-32:cue='lift'
    elif rise>45 and pts[0,1]<-32:cue='clear'
    elif pts[0,1]<-25 and (total>610 or abs(delta[-1,0])>320):cue='smash'
    elif pts[0,1]<-32 and vy>0:cue='drop'
    elif abs(delta[-1,0])<65 and pts[:,1].min()>-26:cue='net'
    elif abs(vx)>275 and abs(vy)<abs(vx)*.55:cue='drive'
    else:cue='push'
    if prev or recent:
        scores.pop('short serve',None)
        scores.pop('flick serve',None)
    scores[cue]=scores.get(cue,0)+(.95 if cue.endswith('serve') else .58)
    pick=max(scores,key=scores.get)
    return pick,scores[pick]/sum(scores.values())


def keep(proposals,threshold):
    chosen=[]
    for e in sorted(proposals,key=lambda v:-v['score']):
        if e['score']>=threshold and all(abs(v['frame']-e['frame'])>=10 for v in chosen):
            chosen.append(e)
    return sorted(chosen,key=lambda v:v['frame'])


def truth(ref):
    return [dict(frame=k,seconds=k/FPS,side=side,shot=shot,player=who,certainty=c,note=note)
            for k,side,who,shot,c,note in ref['events']]


def evaluate(labels,events):
    stats={}
    for metric in ('time','side','exact','far'):
        counts=np.zeros(3,dtype=int)
        for name,actual in labels.items():
            pred=events[name]
            if metric=='far':
                actual=[v for v in actual if v['side']=='far']
                pred=[v for v in pred if v['side']=='far']
            result=score(actual,pred,side=metric!='time')
            correct=result['correct']
            if metric=='exact':
                correct=sum(actual[i]['shot']==pred[j]['shot'] for i,j in result['matches'])
            counts+=[len(actual),len(pred),correct]
        n,m,h=map(int,counts)
        stats[metric]=dict(actual=n,predicted=m,matched=h,recall=round(h/max(n,1),4),
            precision=round(h/max(m,1),4),f1=round(2*h/max(n+m,1),4))
    return stats


def load(root):
    marks=json.loads((root/'marks.json').read_text())
    src=json.loads((root/'sources.json').read_text())
    data={}
    seen=set()
    groups={}
    for name,r in marks.items():
        digest=src[name+'.mp4']['sha256']
        if digest in seen or groups.setdefault(r['view'],r['split'])!=r['split']:
            raise ValueError('Duplicate source or overlapping camera groups')
        seen.add(digest)
        with np.load(root/'motion'/(name+'.npz')) as z:
            if z['sha'].item()!=digest:
                raise ValueError('Clip and marks disagree')
            frames=[v[0] for v in r['events']]
            if sorted(set(frames))!=frames or min(frames)<0 or max(frames)>=len(z['audio']):
                raise ValueError('Invalid annotations')
            if r['split']!='diagnostic':
                data[name]=prepare(z,r['net'],r['near'])
    return marks,data


def fit_profile(root,shared):
    marks,data=load(root)
    dev={k:v for k,v in data.items() if marks[k]['split']=='train'}
    refs={k:truth(marks[k]) for k in dev}
    candidates={}
    for name,d in dev.items():
        models=train({k:v for k,v in dev.items() if k!=name},marks)
        candidates[name]=propose(d,models,shared)
    sweep={}
    for threshold in (.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75):
        events={k:keep(p,threshold) for k,p in candidates.items()}
        sweep[threshold]=evaluate(refs,events)['side']['f1']
    best=[t for t in sweep if sweep[t]==max(sweep.values())]
    threshold=best[len(best)//2]
    package=dict(models=train(dev,marks),shared=shared,threshold=threshold,trained=list(dev))
    joblib.dump(package,root/'portrait.joblib',compress=3)
    report=dict(threshold=threshold,development_sweep=sweep,train=list(dev),
                marks_sha256=hashlib.sha256((root/'marks.json').read_bytes()).hexdigest(),
                method_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (root/'training.json').write_text(json.dumps(report,indent=2))
    return package


def predict(scan,net,near,package):
    d=prepare(scan,net,near)
    return keep(propose(d,package['models'],package['shared']),package['threshold'])


def test_profile(root,package):
    marks,data=load(root)
    refs={k:truth(marks[k]) for k in data if marks[k]['split']=='test'}
    if set(refs).intersection(package['trained']):
        raise ValueError('Training clips are not eligible for evaluation')
    events={k:keep(propose(data[k],package['models'],package['shared']),package['threshold'])
            for k in refs}
    stats=evaluate(refs,events)
    result=dict(metrics=stats,clips={k:evaluate({k:refs[k]},{k:events[k]}) for k in refs},
                predictions=events)
    (root/'evaluation.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(stats))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('shared',type=Path)
    args=parser.parse_args()
    shared=json.loads(args.shared.read_text())['trajectory']
    profile=fit_profile(args.root,shared)
    test_profile(args.root,profile)

