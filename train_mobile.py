"""Train small CPU-only temporal models. Compare on validation before opening test."""
import argparse,csv,io,json,zipfile,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import classification_report,confusion_matrix,f1_score,accuracy_score
from threadpoolctl import threadpool_limits
from train import read_data

def split(data,root):
    with zipfile.ZipFile(root/'labels.zip') as z:
        matches={int(r['id']):{r['winner'],r['loser']} for r in csv.DictReader(io.StringIO(z.read('shuttleset/match.csv').decode('utf-8-sig')))}
    held={39,40,42}
    unseen=set.union(*(matches[k] for k in held))
    parts=[]
    for name,(x,y,_,m) in data.items():
        mask=np.array([g in held if name=='test' else not matches[g]&unseen for g in m])
        parts.append((x[mask,:288].reshape(-1,24,12).transpose(0,2,1).copy(),y[mask],m[mask]))
    assert set(parts[-1][2])==held
    assert not set(parts[0][2])&set(parts[1][2])
    assert all(not matches[g]&unseen for part in parts[:2] for g in set(part[2]))
    return parts

def design(x,kind):
    if kind=='dense':return x.reshape(len(x),1,-1)
    if kind=='graph':
        edges=[(0,1),(0,2),(1,3),(2,4),(3,5),(0,6),(1,7),(6,7),(6,8),(7,9),(8,10),(9,11)]
        a=np.zeros((12,12),np.float32)
        for i,j in edges:a[i,j]=a[j,i]=1
        a/=a.sum(1,keepdims=True)
        neighbours=(a@x.reshape(-1,12,2)).reshape(x.shape)
        x=np.concatenate([x,neighbours],axis=2)
    return np.concatenate([x[:,:-2],x[:,1:-1],x[:,2:]],axis=2)

def forward(x,w,b,u,c):
    h=np.maximum(0,x@w+b)
    return h,h.reshape(len(x),-1)@u+c

def fit(x,y,v,vy,kind,n):
    rng=np.random.default_rng(92)
    x,v=design(x,kind),design(v,kind)
    width=128 if kind=='dense' else 48
    def init(a,b):return (rng.normal(size=(a,b))*np.sqrt(2/a)).astype('f')
    params=[init(x.shape[2],width),np.zeros(width,'f'),init(x.shape[1]*width,n),np.zeros(n,'f')]
    mom=[np.zeros_like(p) for p in params];var=[np.zeros_like(p) for p in params]
    best=-1;step=0
    for epoch in range(22):
        for idx in np.array_split(rng.permutation(len(x)),max(1,len(x)//192)):
            step+=1
            a=x[idx];h,z=forward(a,*params)
            g=np.exp(z-z.max(1,keepdims=True));g/=g.sum(1,keepdims=True)
            g[np.arange(len(idx)),y[idx]]-=1;g/=len(idx)
            d=(g@params[2].T).reshape(h.shape)*(h>0)
            grads=[a.reshape(-1,a.shape[-1]).T@d.reshape(-1,width),d.sum((0,1)),h.reshape(len(idx),-1).T@g,g.sum(0)]
            for p,grad,m,r in zip(params,grads,mom,var):
                m*=.9;m+=.1*grad;r*=.999;r+=.001*grad**2
                p-=.002*(m/(1-.9**step))/(np.sqrt(r/(1-.999**step))+1e-7)
        score=f1_score(vy,forward(v,*params)[1].argmax(1),average='macro')
        if score>best:
            best=score;winner=[p.copy() for p in params];chosen=epoch+1
    print(kind,best,chosen,flush=True)
    return best,chosen,winner

def run(parts,out):
    (x,y,_),(v,vy,_),(t,ty,_)=parts
    labels=np.unique(y);mean=x.mean((0,1));scale=x.std((0,1)).clip(.01)
    x,v,t=[np.clip((a-mean)/scale,-6,6) for a in (x,v,t)]
    results={}
    for kind in ['dense','temporal','graph']:
        results[kind]=fit(x,np.searchsorted(labels,y),v,np.searchsorted(labels,vy),kind,len(labels))
    kind=max(results,key=lambda k:results[k][0])
    params=results[kind][2]
    report=dict(split=[dict(clips=len(a),matches=np.unique(m).tolist()) for a,_,m in parts],
                validation={k:dict(macro_f1=r[0],epoch=r[1]) for k,r in results.items()},selected=kind)
    model=dict(kind=kind,labels=labels.tolist(),mean=mean.tolist(),scale=scale.tolist(),params=[p.tolist() for p in params])
    model['version']=hashlib.sha256(json.dumps(model).encode()).hexdigest()[:12]
    pred=labels[forward(design(t,kind),*params)[1].argmax(1)]
    score=forward(design(t,kind),*params)[1]
    prob=np.exp(score-score.max(axis=1,keepdims=True))
    accepted=prob.max(1)/prob.sum(1)>=.7
    report['selective']=dict(cutoff=.7,accepted=int(accepted.sum()),coverage=float(accepted.mean()),
        accuracy=float((pred[accepted]==ty[accepted]).mean()) if accepted.any() else None)
    report.update(version=model['version'],accuracy=accuracy_score(ty,pred),macro_f1=f1_score(ty,pred,average='macro'),
                  per_class=classification_report(ty,pred,output_dict=True,zero_division=0),labels=model['labels'],
                  confusion=confusion_matrix(ty,pred,labels=labels).tolist())
    print(kind,report['accuracy'],report['macro_f1'],flush=True)
    out.mkdir(exist_ok=True,parents=True)
    (out/'mobile.json').write_text(json.dumps(model,separators=(',',':')))
    (out/'mobile_metrics.json').write_text(json.dumps(report,indent=2))
    return model,report
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--data',type=Path,default=Path('data'))
    cli.add_argument('--out',type=Path,default=Path('artifacts'))
    args=cli.parse_args()
    with threadpool_limits(2):run(split(read_data(args.data)[0],args.data),args.out)
