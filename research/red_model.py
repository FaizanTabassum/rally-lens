"""Fit and run the navy/red-shoe far-side profile using cached footage."""
import argparse
import json
from pathlib import Path

import numpy as np

from predict import pose_windows
from research.court_tracking import calibrate, transform, zone
from research.far_contacts import inputs
from research.flight_context import evidence
from research.rally_segments import flight

TOL=.15
PROFILE='navy-red-far'


def describe(turn,track,path,pose,hz):
    k=turn['frame']
    xy=np.array([turn['x'],turn['y']])
    center=track[k,4:6]/1.5
    scale=track[k,6]/1.5
    dx,dy=(xy-center)/scale
    nearby=track[max(0,k-3):k+4]
    motion=np.nanmax(nearby[:,8])
    before=track[max(0,k-8):k+1]
    wrist=pose[7:14,16]
    visible=wrist[:,2]>.35
    dist=np.linalg.norm(wrist[visible,:2]-xy,axis=1)/scale
    jump=np.linalg.norm(np.diff(wrist[:,:2],axis=0),axis=1)/scale
    swing=np.max(jump[visible[:-1]&visible[1:]],initial=0.)
    a=np.array(turn['incoming'])
    b=np.array(turn['outgoing'])
    approach=a[-1,1:]-a[0,1:] if len(a) else np.zeros(2)
    travel=b[-1,1:]-b[0,1:]
    net=np.nanmin(path[k:k+round(hz*.45),1],initial=xy[1])
    arc=flight(turn,hz) or {}
    # A serve here starts next to a still torso. Look for a release and
    # downward fall before acceleration across the tape.
    release=(len(a)>=6 and -2.35<dx<-.55 and .38<dy<1.6
             and 9<approach[1]<32 and -20<approach[0]<3
             and np.nanmax(before[:,8])<.06 and travel[1]<-14 and net<158)
    reach=min(2.3,float(np.min(dist,initial=2.3))) if len(dist) else 1.75
    overhead=dy<-1.25 and motion>.075
    strike=(swing>=.14 and reach<1.6 and np.hypot(dx,dy)<2.8)
    features=dict(
        distance=min(3.3,np.hypot(dx,dy)),wrist=reach,swing=min(.85,swing),motion=min(.15,motion),
        wide=np.nanmax(nearby[:,2])/scale/1.5,
        approach=min(75,np.linalg.norm(approach)),exit=min(160,np.linalg.norm(travel)),
        high_exit=net<155,up=travel[1]<-12,reverse=approach[0]>5 and travel[0]<-4,
        strong=motion>.075 and net<160,release=release,
        reliable=arc.get('reliable',False),overhead=overhead,
        supported=overhead or strike or release,compact_release=release and np.nanmax(before[:,2])<.8*scale,
        stationary=swing<.14 and not release and not overhead)
    return {j:float(v) for j,v in features.items()},dict(
        out_of_reach=bool(not overhead and reach>1.6 and np.hypot(dx,dy)>2.55),
        contact_height=round(float(-dy),2),vertical_px=round(float(travel[1]),1),
        speed_px_s=arc.get('px_s'),release=bool(release),observed=bool(track[k,9]))


def samples(folder,work,config):
    name=folder.name
    meta,tr,path,turns,picks=inputs(folder,work/'red'/(name+'.npz'))
    hz=meta['sample_rate']
    matrix,_=calibrate(config,meta['video'])
    adjacent=[e['frame'] for e in turns if (flight(e,hz) or {}).get('reliable')]
    rows=[]
    with np.load(work/'crops'/(name+'.npz')) as z,np.load(work/'red'/(name+'.npz')) as raw:
        if (z['start']!=meta['start'] or z['source'].item()!=raw['source'].item()
                or not np.array_equal(z['keys'],[e['frame'] for e in picks])):
            raise ValueError('Mismatched pose crops')
        for e,p in zip(picks,z['pose'],strict=True):
            k=e['frame']
            feat,details=describe(e,tr,path,p,hz)
            x,y=transform([tr[k,:2]],matrix)[0]
            position=zone(x,y) if -1<x<7.1 and -.8<y<6.7 else 'unknown'
            depth={'front':1,'mid':2,'rear':3}.get(position.split()[-1],0)
            gaps=[min((s*(j-k)/hz for j in adjacent if .28<s*(j-k)/hz<2.7),default=0.)
                  for s in (-1,1)]
            if details['release']:
                gaps[0]=0.
            feat['neighbour']=float(any(gaps))
            vectors=pose_windows([r if np.isfinite(r).all() else None for r in p],10,hz/2)
            rows.append(dict(clip=name,frame=k,t=round(meta['start']+k/hz,5),source=e['source'],
                             zone=position,context=[*gaps,depth],features=feat,vectors=vectors,**details))
    return rows


def matches(marks,rows):
    from research.rally_score import pairs
    return pairs([[1-abs(t-e['t']) for e in rows] for t,_ in marks],1-TOL-1e-10)


def scorable(rows,ref):
    return [r for r in rows if all(abs(r['t']-t)>.20 for t in ref.get('ignore',[]))]


def train(data,refs):
    from sklearn.linear_model import LogisticRegression
    x,y=[],[]
    for name,ref in refs.items():
        rows=scorable(data[name],ref)
        keep={j for i,j in matches(ref['marks'],rows)}
        for j,r in enumerate(rows):
            x.append(r['features'])
            y.append(int(j in keep))
    keys=sorted(x[0])
    a=np.asarray([[r[k] for k in keys] for r in x])
    mean,scale=a.mean(0),a.std(0)
    scale[scale<1e-6]=1.
    model=LogisticRegression(class_weight='balanced').fit((a-mean)/scale,y)
    return dict(profile=PROFILE,keys=keys,mean=mean.tolist(),scale=scale.tolist(),
                weights=model.coef_[0].tolist(),bias=float(model.intercept_[0]),
                clips=list(refs),positives=sum(y),negatives=len(y)-sum(y))


def predict(rows,model):
    for r in rows:
        x=np.array([r['features'][k] for k in model['keys']])
        z=np.dot((x-model['mean'])/model['scale'],model['weights'])+model['bias']
        score=1/(1+np.exp(-np.clip(z,-80,80)))
        r['score']=round(float(score),5)


def select(rows,threshold):
    kept=[]
    for e in sorted(rows,key=lambda e:-e['score']):
        if not e['out_of_reach'] and e['score']>=threshold and all(abs(e['t']-q['t'])>.30 for q in kept):
            kept.append(e)
    return sorted(kept,key=lambda e:e['t'])


def fit(data,refs,validation):
    train_set={n:v for n,v in refs.items() if n!=validation}
    model=train(data,train_set)
    rows=scorable(data[validation],refs[validation])
    predict(rows,model)
    marks=refs[validation]['marks']
    def quality(t):
        kept=select(rows,t)
        return 2*len(matches(marks,kept))/(len(kept)+len(marks)), -abs(t-.5)
    threshold=max([.30,.35,.40,.45,.50,.55,.60,.65,.70],key=quality)
    model.update(threshold=threshold,validation=validation,validation_f1=quality(threshold)[0])
    return model


def classify(rows,base,folder):
    from predict import logits as score_windows
    blend=json.loads((folder/'selection.json').read_text())
    expert=json.loads((folder/'expert.json').read_text())
    labels=blend['labels']
    if labels!=base['labels'] or labels!=expert['labels']:
        raise ValueError('Shot class order differs')
    valid=[r for r in rows if len(r['vectors'])>=2]
    for r in rows:
        r.update(top=[],shot='Uncertain',basis='insufficient pose')
    if valid:
        x=np.vstack([r['vectors'] for r in valid])[:,:288].reshape(-1,24,12).transpose(0,2,1)
        w=blend['weight']
        logits=(1-w)*score_windows(base,x)+w*score_windows(expert,x)
        extra=evidence(np.load(folder/'context.npy'),[r['context'] for r in valid])
        i=0
        for r,adjustment in zip(valid,extra,strict=True):
            j=i+len(r['vectors'])
            z=logits[i:j]+blend['gamma']*adjustment
            p=np.exp(z-z.max(axis=1,keepdims=True))
            prob=(p/p.sum(axis=1,keepdims=True)).mean(0)
            r['top']=[[labels[u],round(float(prob[u]),4)] for u in np.argsort(-prob)[:3]]
            r.update(shot=r['top'][0][0].title(),basis='pose + estimated flight')
            i=j
    for r in rows:
        # Separate the model vote from interpretable camera-specific corrections.
        r['cue']='overhead' if r['contact_height']>1.25 else 'low' if r['contact_height']<-.35 else 'body height'
        if r['release']:
            r.update(shot='Serve',basis='release and rising flight')
        elif r['contact_height']<-.35 and r['vertical_px']<-50 and r['features']['approach']>30:
            r.update(shot='Lift',basis='low contact and rising flight')
        elif r['top'] and r['top'][0][1]<.40:
            r.update(shot='Uncertain',basis='weak vote')
        elif r['top'] and r['shot'].endswith('Serve'):
            r.update(shot='Serve')
        if r['shot']=='Serve' and not r['release'] and r['context'][0]:
            r.update(shot='Uncertain',basis='possible mid-rally serve error')
        if r['contact_height']>1.25 and r['shot'] in ('Serve','Lift','Net Shot'):
            r.update(shot='Uncertain',basis='high contact conflicts with vote')


def dump(row):
    return {k:v for k,v in row.items() if k not in ('vectors','features')}


def save(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('court',type=Path)
    parser.add_argument('folders',type=Path,nargs='+')
    parser.add_argument('--fit',type=Path,help='development references')
    parser.add_argument('--validation',default='pairs')
    parser.add_argument('--base',type=Path,default=Path('data/strokes/current.json'))
    args=parser.parse_args()
    work=args.work
    cfg=json.loads(args.court.read_text())
    data={p.name:samples(p,work,cfg) for p in args.folders}
    if len(data)!=len(args.folders):
        raise ValueError('Clip names must be unique')
    target=work/'fit'/'red.json'
    if args.fit:
        refs=json.loads(args.fit.read_text())
        if refs.keys()!=data.keys():
            raise ValueError('Only include development clips when fitting')
        tuning=fit(data,refs,args.validation)
        save(work/'fit'/'selection-contact.json',tuning)
        model=train(data,refs)
        model['threshold']=tuning['threshold']
        model['intervals']=[]
        for p in args.folders:
            m=json.loads((p/'summary.json').read_text())
            model['intervals'].append([m['start'],m['start']+m['seconds']])
        save(target,model)
    else:
        model=json.loads(target.read_text())
    base=json.loads(args.base.read_text())
    (work/'predictions').mkdir(exist_ok=True)
    for name,rows in data.items():
        predict(rows,model)
        kept=select(rows,model['threshold'])
        classify(kept,base,work/'fit')
        save(work/'predictions'/(name+'.json'),[dump(r) for r in kept])
        print(name,len(rows),len(kept))


if __name__=='__main__':
    main()
