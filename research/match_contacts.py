"""Local 60 Hz doubles contact experiment. Keep the recording's clips disjoint."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import find_peaks
from sklearn.ensemble import ExtraTreesClassifier

from research.rally_score import pairs
from research.shuttle_path import candidates

FPS=60
DEV=('early','tune','extra','learn','gap')


def marks(root,name):
    with (root/f'{name}-marks.csv').open() as f:
        return [{**r,'frame60':int(r['frame60']),'seconds':float(r['seconds'])}
                for r in csv.DictReader(f)]


def subset(points,start,size):
    lo,hi=np.searchsorted(points[:,0],[start,start+size])
    a=points[lo:hi].copy()
    a[:,0]-=start
    return a


def fuse(peaks,points):
    """Associate moving yellow components with TrackNet on the source clock."""
    n=2*len(peaks)
    xy=np.full((n,2),np.nan)
    # ffmpeg's 60 -> 30 fps filter keeps the second image in each pair.
    xy[1::2]=np.where(peaks[:,2:3]>=.38,peaks[:,:2],np.nan)
    size=np.zeros(n)
    change=np.zeros(n)
    valid=(points[:,3]*points[:,4]>=4)&(points[:,3]*points[:,4]<85)&(
        points[:,6]>=183)&(points[:,8]>.42)&(points[:,7]>10)
    q=points[valid]
    if not len(q):
        return xy,size,change
    frame=q[:,0].astype(int)
    ref=xy[frame].copy()
    even=(frame%2==0)&(frame>0)
    ref[even]=(xy[frame[even]-1]+xy[frame[even]+1])*.5
    dist=np.linalg.norm(ref-q[:,1:3],axis=1)
    # Check agreement with earlier and later observations. This rejects most
    # shirt details, racket heads and bright static spectator highlights.
    votes=np.zeros(len(q))
    for step in [-3,-2,-1,1,2,3]:
        ix=np.searchsorted(frame,frame+step)
        for j in range(3):
            z=np.minimum(ix+j,len(frame)-1)
            d=np.linalg.norm(q[z,1:3]-q[:,1:3],axis=1)
            votes+=((frame[z]==frame+step)&(d>.6*abs(step))&(d<20*abs(step)))
    quality=4*np.exp(-np.nan_to_num(dist,nan=100.)/8)+np.minimum(votes,6)*.54
    quality+=np.minimum(q[:,7]/80.,1.)+.4*(q[:,6]>205)-.04*np.maximum(0,q[:,3]*q[:,4]-27)
    quality-=np.where(np.isfinite(dist)&(dist>20),2.,0.)
    take=np.lexsort((-quality,frame))
    take=take[np.r_[True,np.diff(frame[take])!=0]]
    take=take[(quality[take]>3.05)|((dist[take]<6)&(votes[take]>0))]
    idx=frame[take]
    xy[idx]=q[take,1:3]
    size[idx]=np.sqrt(q[take,3]*q[take,4])
    change[idx]=q[take,7]
    for step in [1,2]:
        a,b,c=xy[:-2*step],xy[step:-step],xy[2*step:]
        bad=(np.linalg.norm(a-c,axis=1)<42*step)&(np.linalg.norm(b-(a+c)/2,axis=1)>24*step)
        idx=np.flatnonzero(bad)+step
        xy[idx]=np.nan
        size[idx]=change[idx]=0
    return xy,size,change


def fit(xy,dt):
    """Extrapolate one side of a contact back to the proposed impact frame."""
    k=np.arange(len(xy))[:,None]+dt
    pts=xy[k.clip(0,len(xy)-1)]
    ok=np.isfinite(pts[:,:,0])&(k>=0)&(k<len(xy))
    count=ok.sum(1)
    weight=ok/np.maximum(count,1)[:,None]
    tmean=(weight*dt).sum(1,keepdims=True)
    t=dt-tmean
    pts=np.nan_to_num(pts)
    mean=(weight[:,:,None]*pts).sum(1)
    v=((t*weight)[:,:,None]*pts).sum(1)/np.maximum((t*t*weight).sum(1,keepdims=True),.2)
    residual=pts-mean[:,None]-t[:,:,None]*v[:,None]
    err=np.sqrt((weight*(residual**2).sum(2)).sum(1))
    return mean-tmean*v,v,err,count


def features(scan,obs,fusion=True,*,intro_seconds=76):
    start=round(scan['times'][0]*FPS)
    peaks=scan['peaks']
    # A final unmatched source frame can yield a partial last sampling pair.
    if obs is None and fusion:
        raise ValueError('Fusion requires synchronized observations')
    n=2*len(peaks) if obs is None else min(2*len(peaks),len(obs['gray'])-start)
    if n<2*len(peaks)-1: raise ValueError('Incomplete recording')
    points=subset(obs['yellow'],start,n) if fusion else np.empty((0,9))
    xy,size,change=fuse(peaks,points)
    xy,size,change=xy[:n],size[:n],change[:n]
    f={}
    norm=lambda x: np.linalg.norm(x,axis=1)
    for duration in [6,12]:
        steps=np.arange(1,duration+1)
        a,u,e,l=fit(xy,-steps)
        b,v,h,r=fit(xy,steps)
        pos=np.where((l<2)[:,None],b,np.where((r<2)[:,None],a,(a+b)/2))
        speed=norm(v)
        approach=norm(u)
        valid=(l>=2)&(r>=2)
        jump=norm(v-u)
        cosine=(u*v).sum(1)/np.maximum(.1,speed*approach)
        quality=valid/(1+(e+h)/6+norm(a-b)/15)
        for key,value in dict(pre=l,post=r,in_speed=approach,out_speed=speed,
                dx=v[:,0],dy=v[:,1],vx=u[:,0],vy=u[:,1],x=pos[:,0],y=pos[:,1],
                turn=cosine,jump=jump,fit_in=e,fit_out=h,separation=norm(a-b),
                reversal=quality*jump*(1-cosine),thrust=quality*jump,
                departure=speed/(1+h)*(r/duration),arrival=approach/(1+e)*(l/duration)).items():
            f[f'{key}{duration}']=value
    def window(name,x,width):
        f[name]=uniform_filter1d(x.astype(float),width,mode='constant')
    window('visibility',np.isfinite(xy[:,0]),51)
    window('tracking',np.repeat(peaks[:,2],2)[:n],23)
    if fusion:
        window('motion',change,15)
        window('size',size,11)
        window('yellow',size>0,43)
    if obs is None:
        # Retain the stroke vector layout in silent TrackNet-only profiles.
        f['low5'] = np.zeros(n)
        f['high5'] = np.zeros(n)
    else:
        gray=obs['gray'][start:start+n].astype(float)
        motion=np.abs(np.diff(gray,axis=0,prepend=gray[:1]))[:,10:35,:70].mean((1,2))
        window('play',motion,43)
        window('action',motion,11)
        # Broadband transients in this export lag the image by about 11 frames.
        # Clip before shifting to avoid borrowing sound from the next split.
        audio=obs['audio'][start:start+n]
        if len(audio)<n:
            raise ValueError('Incomplete source')
        for name,s in [('low',audio[:,:2].mean(1)),('high',audio[:,2:].mean(1))]:
            for width in [5,15]:
                f[name+str(width)]=np.pad(maximum_filter1d(s,width,mode='constant')[11:],(0,11))
            window(name+'context',s,51)
    # Motion around the strike helps separate live play from shuttle pickups.
    for tag,sign in [('before',-1),('after',1)]:
        times=np.arange(n)[:,None]+sign*np.arange(4,35)
        times=times.clip(0,n-1)
        if obs is not None:
            f['players_'+tag]=motion[times].mean(1)
        f['net_'+tag]=np.repeat(peaks[:,2],2)[:n][times].mean(1)
        f['air_'+tag]=(xy[times,1]<157).mean(1)
        f['floor_'+tag]=(xy[times,1]>210).mean(1)
        if fusion:
            f['streak_'+tag]=change[times].mean(1)
    if obs is not None:
        f['acceleration']=f['players_after']-f['players_before']
    f['enter_air']=f['air_after']-f['air_before']
    f['rising']=np.maximum(0,-f['dy12'])*f['post12']/(1+f['fit_out12'])
    ok=np.ones(n,bool)
    # The original tournament export opens with a highlight reel.
    if start<intro_seconds*FPS:
        ok[:round(intro_seconds*FPS)-start]=False
    for cut in scan['cuts']:
        ok[max(0,2*cut-15):2*cut+16]=False
    return dict(features=f,frame=np.arange(n)+start,ok=ok,xy=xy)


def design(data):
    return np.column_stack(list(data['features'].values()))


def train(clips,labels):
    xs,ys,sides,contacts=[],[],[],[]
    for d,truth in zip(clips,labels):
        x=design(d)
        k=d['frame']
        targets=np.array([r['frame60'] for r in truth])
        if len(targets)==0 or targets.min()<k[0] or targets.max()>k[-1]:
            raise ValueError('Bad training marks')
        dist=np.min(abs(k[:,None]-targets),axis=1)
        use=((dist<=2)|(dist>=7))&d['ok']
        xs.append(x[use])
        ys.append(dist[use]<=2)
        for r in truth:
            contacts.extend(x[abs(k-r['frame60'])<=2])
            sides.extend([r['side']=='near']*sum(abs(k-r['frame60'])<=2))
    def model(x,y):
        clf=ExtraTreesClassifier(n_estimators=220,min_samples_leaf=3,random_state=19,
                                n_jobs=2,class_weight='balanced')
        return clf.fit(x,y)
    return model(np.vstack(xs),np.concatenate(ys)),model(contacts,sides)


def predict(models,d):
    x=design(d)
    prob=models[0].predict_proba(x)[:,1]
    conf=models[1].predict_proba(x)[:,1]
    prob[~d['ok']]=0
    peaks=find_peaks(np.r_[0,prob,0],distance=15,height=.05)[0]-1
    result=[]
    for i in peaks:
        f=d['features']
        result.append(dict(frame60=int(d['frame'][i]),seconds=round(float(d['frame'][i]/60),4),
                    score=round(float(prob[i]),4),side='near' if conf[i]>=.5 else 'far',
                    near_score=round(float(conf[i]),4),
                    **{k:round(float(f[k][i]),2) for k in ['x6','y6','dx6','dy6','pre6','post6','separation6']}))
    return result


def score(truth,events,side=False):
    matches=pairs([[1-abs(r['seconds']-p['seconds']) if not side or r['side']==p['side']
                    else -1 for p in events] for r in truth],.85-1e-8)
    t=len(matches)
    return dict(marked=len(truth),predicted=len(events),correct=t,missed=len(truth)-t,
                extra=len(events)-t,precision=round(t/max(1,len(events)),4),
                recall=round(t/max(1,len(truth)),4),f1=round(2*t/max(1,len(truth)+len(events)),4),
                matches=matches)


def load(root,names):
    with np.load(root/'observations.npz') as obs:
        recording={k:obs[k] for k in obs.files}
    scans={}
    for name in names:
        with np.load(root/name/'scan.npz') as z:
            if z['source'].item()!=recording['src'].item() or z['fps']!=30 or z['native']!=60:
                raise ValueError('Mismatched scan')
            scans[name]={k:z[k] for k in z.files}
    spans=sorted((round(s['times'][0]*60),round(s['times'][0]*60)+2*len(s['peaks'])) for s in scans.values())
    if any(a[1]>b[0] for a,b in zip(spans,spans[1:])):
        raise ValueError('Overlapping scan intervals')
    return recording,scans


def rallies(proposals,cutoff):
    """Link adjacent strokes and softly prefer alternating sides in a rally."""
    groups=[]
    for p in proposals:
        if p['score']<cutoff:continue
        if not groups or p['seconds']-groups[-1][-1]['seconds']>1.7:
            groups.append([])
        groups[-1].append(p.copy())
    out=[]
    for group in groups:
        if len(group)<2:continue
        # A missing stroke is possible. Do not force an alternation on long gaps.
        prob=np.clip([p['near_score'] for p in group],.01,.99)
        costs=-np.log(np.stack([1-prob,prob],axis=1))
        prev=np.zeros_like(costs,dtype=int)
        for i in range(1,len(group)):
            gap=group[i]['seconds']-group[i-1]['seconds']
            penalty=np.clip((1.25-gap)*3,0,1.8)
            routes=costs[i-1,:,None]+penalty*np.eye(2)
            prev[i]=routes.argmin(axis=0)
            costs[i]+=routes.min(axis=0)
        state=costs[-1].argmin()
        for i in reversed(range(len(group))):
            group[i]['side']=['far','near'][state]
            state=prev[i,state]
        for i,r in enumerate(group):
            r['opener']=i==0
            r['gap_to_next']=round(group[i+1]['seconds']-r['seconds'],4) if i+1<len(group) else None
            out.append(r)
    return out


def develop(root,scans,obs,fusion):
    """Tune only on earlier groups. The long rally crossing 249 s stays together."""
    clips={k:features(scans[k],obs,fusion) for k in DEV}
    ref={k:marks(root,k) for k in DEV}
    predicted={}
    for fold in [('early',),('tune','extra'),('learn','gap')]:
        tr=[k for k in DEV if k not in fold]
        model=train([clips[k] for k in tr],[ref[k] for k in tr])
        for k in fold:predicted[k]=predict(model,clips[k])
    pool=sum(ref.values(),[])
    sweep=[]
    for t in range(20,61,5):
        events=sum([rallies(predicted[k],t/100) for k in DEV],[])
        sweep.append(dict(cutoff=t/100,timing=score(pool,events)['f1'],
                          with_side=score(pool,events,True)['f1']))
    chosen=max(sweep,key=lambda r:(r['timing'],r['with_side']))
    return train(list(clips.values()),list(ref.values())),chosen,sweep


FAMILIES={'jump_smash':'smash','smash':'smash','attack':'attack','net':'net',
          'lift':'lift','defensive_lift':'lift','block':'block','drive':'drive','push':'push',
          'short_serve':'serve'}


def stroke_vector(d,k,side,gap):
    """Partial flight geometry in image coordinates, not physical speed."""
    i=k-d['frame'][0]
    f=d['features']
    flight=d['xy'][i+1:i+1+min(28,round(FPS*gap) if gap else 20)]
    good=flight[np.isfinite(flight[:,0])]
    height=float(good[:,1].min()) if len(good) else 0
    return [f[key][i] for key in ('x6','y6','dx6','dy6','dx12','dy12','in_speed12',
            'out_speed6','out_speed12','fit_out12','high5','low5','air_after',
            'air_before','floor_after')]+[height,float(side=='near'),gap or 0.]


def train_strokes(root,clips,names=DEV):
    x,y=[],[]
    for key in names:
        rows=marks(root,key)
        for i,row in enumerate(rows):
            family=FAMILIES.get(row['shot'])
            if not family or family=='serve':continue
            nxt=rows[i+1] if i+1<len(rows) else None
            gap=nxt['seconds']-row['seconds'] if nxt and nxt['rally']==row['rally'] else None
            for delta in range(-2,3):
                x.append(stroke_vector(clips[key],row['frame60']+delta,row['side'],gap))
                y.append(family)
    clf=ExtraTreesClassifier(n_estimators=180,min_samples_leaf=4,random_state=13,n_jobs=2)
    return clf.fit(x,y)


def hints(model,d,events):
    for p in events:
        # Rally starts are only serve suggestions, including clip boundaries.
        if p['opener']:
            p.update(hint='serve',hint_score=None)
        else:
            x=stroke_vector(d,p['frame60'],p['side'],p['gap_to_next'])
            prob=model.predict_proba([x])[0]
            p.update(hint=str(model.classes_[prob.argmax()]),hint_score=round(float(prob.max()),4))


def original(scan,obs,colour):
    start=round(scan['times'][0]*30)
    yellow=subset(obs['base'],start,len(scan['peaks'])) if colour else np.empty((0,6))
    turns=candidates(scan['peaks'],30,scan['cuts'],yellow)[2]
    return [dict(seconds=float(scan['times'][e['frame']])) for e in turns]


def evaluate(truth,events):
    result=score(truth,events)
    if not events or 'side' in events[0]:
        result['with_side']=score(truth,events,True)
        result['per_side']={s:score([r for r in truth if r['side']==s],
                                     [e for e in events if e['side']==s]) for s in ['near','far']}
    return result


def run(root):
    import joblib
    names=(*DEV,'test','end')
    obs,scans=load(root,names)
    models,chosen,cv=develop(root,scans,obs,True)
    base_models,base_choice,base_cv=develop(root,scans,obs,False)
    clips={name:features(scans[name],obs) for name in names}
    shot_model=train_strokes(root,clips)
    joblib.dump(dict(contact=models[0],side=models[1],shot=shot_model,
                feature_order=list(clips['early']['features']),cutoff=chosen['cutoff'],
                source=obs['src'].item(),development=DEV),root/'doubles.joblib',compress=3)
    events={}
    for name,d in clips.items():
        predictions=rallies(predict(models,d),chosen['cutoff'])
        hints(shot_model,d,predictions)
        events[name]=predictions
    base_clip=features(scans['test'],obs,False)
    baseline=rallies(predict(base_models,base_clip),base_choice['cutoff'])
    truth=marks(root,'test')
    report=dict(development=dict(count=sum(len(marks(root,n)) for n in DEV),selected=chosen,
                                 without_yellow=base_choice,sweep=cv,without_yellow_sweep=base_cv),
                test={k:evaluate(truth,v) for k,v in [
                    ('tracknet_turns',original(scans['test'],obs,False)),
                    ('colour_turns',original(scans['test'],obs,True)),
                    ('without_yellow',baseline),('fusion',events['test'])]})
    chosen_test=report['test']['fusion']
    typed=[(FAMILIES[r['shot']],events['test'][j]['hint'])
           for i,j in chosen_test['matches'] for r in [truth[i]] if r['shot'] in FAMILIES]
    report['hints']=dict(eligible=sum(r['shot'] in FAMILIES for r in truth),matched=len(typed),
                         correct=sum(t==p for t,p in typed),
                         serves=sum(t==p=='serve' for t,p in typed),
                         proposed_serves=sum(e['opener'] for e in events['test']))
    for filename,data in [('scores',report),('predictions',events)]:
        (root/f'{filename}.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    for key,s in report['test'].items():
        print(key,{k:v for k,v in s.items() if not isinstance(v,(list,dict))})
    print('timing + side',chosen_test['with_side']['f1'])
    print('families',report['hints'])


def prepare(movie,root):
    """Rebuild the selected match's local input caches if needed."""
    from research.match_observe import collect
    from research.vision_scan import scan,Tracker
    collect(movie,root/'observations.npz')
    tracker=Tracker(threads=3)
    for name,start,length in [('early',55,134.),('tune',189,60.),('extra',249,51.),
                              ('learn',300,60.),('gap',360,60.),('test',420,80.),
                              ('end',500,26.05)]:
        scan(movie,root/name/'scan.npz',start,length,tracker=tracker)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--movie',type=Path,help='Build caches from the Smash Hut 720p recording')
    args=parser.parse_args()
    if args.movie:prepare(args.movie,args.root)
    run(args.root)
