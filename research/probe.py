"""Fit small classification heads on frozen, hitter-centred video features."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

MODEL = "facebook/vjepa2-vitl-fpc64-256"
REVISION = "b3c1679b7c34d3255ef3547f27c7b226aefab26f"
LABELS = set("block|clear|cross-net|drive|drop|lift|long serve|net kill|net shot|push|short serve|smash".split("|"))
SPLITS = ("train","val","test")


def clip(path, contact, crop, frames=16, size=256):
    """Sample a constant-rate video around contact. Crop is normalized xyxy."""
    import cv2
    cap=cv2.VideoCapture(str(path))
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not np.isfinite(fps) or fps<=0:
            raise ValueError(f"Cannot read {path}")
        x,y,u,v=crop
        if not (0<=x<u<=1 and 0<=y<v<=1 and np.isfinite(contact) and contact>=.5):
            raise ValueError("Need a valid hitter crop and a complete one-second window")
        ids=np.rint(np.linspace(contact-.5,contact+.5,frames)*fps).astype(int)
        if ids[-1]>=cap.get(cv2.CAP_PROP_FRAME_COUNT) or len(set(ids))<frames:
            raise ValueError("Insufficient distinct frames around contact")
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(ids[0]))
        result=[]
        for i in range(ids[0],ids[-1]+1):
            ok,img=cap.read()
            if not ok:raise ValueError(f"Decode failed at frame {i}")
            if i!=ids[len(result)]:continue
            h,w=img.shape[:2]
            roi=img[round(y*h):round(v*h),round(x*w):round(u*w)]
            if min(roi.shape[:2])<16:raise ValueError("Hitter crop too small")
            # Square padding preserves the racket and feet through centre cropping.
            a,b=roi.shape[:2];n=max(a,b)
            square=np.zeros((n,n,3),np.uint8)
            square[(n-a)//2:(n-a)//2+a,(n-b)//2:(n-b)//2+b]=roi
            result.append(cv2.cvtColor(cv2.resize(square,(size,size)),cv2.COLOR_BGR2RGB))
        return np.stack(result)
    finally:
        cap.release()


class Encoder:
    def __init__(self,local=None,device='cpu'):
        import torch
        from transformers import AutoVideoProcessor,AutoModel
        self.torch=torch
        source=str(local or MODEL)
        kwargs=dict(local_files_only=True) if local else dict(revision=REVISION)
        self.processor=AutoVideoProcessor.from_pretrained(source,**kwargs)
        model,info=AutoModel.from_pretrained(source,**kwargs,attn_implementation='sdpa',output_loading_info=True)
        for key in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'):
            if info.get(key):
                raise ValueError(f'Incomplete V-JEPA checkpoint {key}: {info[key][:3]}')
        self.model=model.eval().requires_grad_(False).to(device)
        self.device=device

    def __call__(self,frames):
        with self.torch.inference_mode():
            video=self.torch.from_numpy(frames).permute(0,3,1,2).contiguous()
            batch=self.processor(video,return_tensors='pt')
            tokens=self.model.get_vision_features(batch['pixel_values_videos'].to(self.device))
            from research.distilled import pooled_feature
            feature,self.channel_share=pooled_feature(tokens)
            if feature.shape!=(1024,) or not np.isfinite(feature).all():
                raise ValueError("Invalid embedding")
            return feature


def manifest(path):
    owners={};seen=set();rows=[]
    with path.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if r['reviewed'].strip().lower()!='true':continue
            split=r['split'].strip()
            shot=r['stroke'].strip().lower()
            if split not in SPLITS or shot not in LABELS:raise ValueError("Invalid split or stroke")
            video=(path.parent/r['video']).resolve()
            contact=float(r['contact_s'])
            for field,value in [('file',str(video)),('match',r['match']),('player',r['player'])]:
                key=(field,value.strip().casefold())
                if not key[1] or owners.setdefault(key,split)!=split:
                    raise ValueError(f"Missing or cross-split {field}: {value}")
            key=(video,round(contact,3))
            if key in seen:raise ValueError("Duplicate contact")
            seen.add(key)
            rows.append(dict(video=video,contact=contact,split=split,shot=shot,
                             crop=tuple(float(r[k]) for k in ('x1','y1','x2','y2')),
                             pose=(path.parent/r['pose']).resolve() if r.get('pose') else None))
    labels=[{r['shot'] for r in rows if r['split']==split} for split in SPLITS]
    if len(labels[0])<2 or not labels[0]==labels[1]==labels[2]:
        raise ValueError("Need the same two or more reviewed classes in train, val and test")
    if any(r['pose'] for r in rows) and not all(r['pose'] for r in rows):
        raise ValueError("Pose comparison requires one sequence per clip")
    return rows


def benchmark(inputs,y,split,out,model=MODEL,revision=REVISION):
    from sklearn.linear_model import LogisticRegression
    from inspect import signature
    use_alpha="alpha" in signature(LogisticRegression).parameters
    from sklearn.metrics import accuracy_score,confusion_matrix,f1_score,classification_report
    from sklearn.preprocessing import StandardScaler
    train,val,test=(split==s for s in SPLITS)
    labels=np.unique(y[train])
    out.mkdir(exist_ok=True,parents=True)
    results={}
    probabilities={}
    for kind,x in inputs.items():
        scale=StandardScaler().fit(x[train])
        z=scale.transform(x)
        best=-1
        for c in (.001,.01,.1,1.):
            reg={'alpha':1/c} if use_alpha else {'C':c}
            head=LogisticRegression(**reg,class_weight='balanced',max_iter=2000).fit(z[train],y[train])
            score=f1_score(y[val],head.predict(z[val]),labels=labels,average='macro',zero_division=0)
            if score>best:best,chosen,chosen_c=score,head,c
        if kind in ('video','pose'):
            probabilities[kind]=chosen.predict_proba(z)
        pred=chosen.predict(z[test])
        results[kind]=dict(C=chosen_c,validation_macro_f1=best,
            accuracy=accuracy_score(y[test],pred),macro_f1=f1_score(y[test],pred,average='macro'),
            per_class=classification_report(y[test],pred,zero_division=0,output_dict=True),
            confusion=confusion_matrix(y[test],pred,labels=labels).tolist())
        np.savez_compressed(out/(kind+'.npz'),mean=scale.mean_,scale=scale.scale_,
                            weights=chosen.coef_,bias=chosen.intercept_,labels=labels)
    if len(probabilities)==2:
        # Choose the video contribution on validation clips only.
        def blend(weight):
            p=weight*probabilities['video']+(1-weight)*probabilities['pose']
            return labels[p.argmax(axis=1)]

        def score(weight):
            return f1_score(y[val],blend(weight)[val],labels=labels,average='macro',zero_division=0)

        weight=max((.5,.25,.75,0.,1.),key=score)
        pred=blend(weight)[test]
        results['late_fusion']=dict(video_weight=weight,validation_macro_f1=score(weight),
            accuracy=accuracy_score(y[test],pred),
            macro_f1=f1_score(y[test],pred,labels=labels,average='macro',zero_division=0),
            per_class=classification_report(y[test],pred,zero_division=0,output_dict=True),
            confusion=confusion_matrix(y[test],pred,labels=labels).tolist())
    report=dict(model=model,revision=revision,classes=labels.tolist(),
                counts={s:int(sum(split==s)) for s in SPLITS},results=results)
    (out/'metrics.json').write_text(json.dumps(report,indent=2))
    return report


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('manifest',type=Path,nargs='?')
    cli.add_argument('--smoke',type=Path,help='One video to verify the encoder without fitting')
    cli.add_argument('--contact',type=float,default=1.)
    cli.add_argument('--crop',nargs=4,type=float,default=(0,0,1,1))
    cli.add_argument('--local',type=Path,help='Existing pinned checkpoint directory')
    cli.add_argument('--vjepa21-repo',type=Path,help='Local Meta vjepa2 source, with --local pointing to the distilled ViT-L .pt file')
    cli.add_argument('--device',default='cpu',choices=['cpu','mps','cuda'])
    cli.add_argument('--out',type=Path,default=Path('data/probe'))
    args=cli.parse_args()
    size,model,revision=256,MODEL,REVISION
    if args.vjepa21_repo:
        from research.distilled import DistilledEncoder,NAME
        if not args.local or not args.local.is_file():
            cli.error('V-JEPA 2.1 requires --local vjepa2_1_vitl_dist_vitG_384.pt')
        with args.local.open('rb') as f:
            revision=hashlib.file_digest(f,'sha256').hexdigest()
        size,model=384,NAME
        args.out=args.out/'vjepa21'/revision[:16]
    def make_encoder():
        if args.vjepa21_repo:
            return DistilledEncoder(args.vjepa21_repo,args.local,args.device)
        return Encoder(args.local,args.device)
    if args.smoke:
        encoder=make_encoder()
        x=encoder(clip(args.smoke,args.contact,args.crop,size=size))
        print(f'{model}: {x.size} features, norm {np.linalg.norm(x):.3f}, largest channel {encoder.channel_share:.2%} of energy')
        return
    if not args.manifest:cli.error('Supply a manifest or --smoke')
    rows=manifest(args.manifest)
    cache=args.out/'cache'
    cache.mkdir(parents=True,exist_ok=True)
    vectors=[];poses=[];encoder=None
    for r in rows:
        video=r['video']
        key=(model,revision,'norm-check-v2-16',size,str(args.local),str(video),video.stat().st_mtime_ns,r['contact'],r['crop'])
        p=cache/(hashlib.sha256(repr(key).encode()).hexdigest()+'.npy')
        if not p.exists():
            if encoder is None:encoder=make_encoder()
            x=encoder(clip(video,r['contact'],r['crop'],size=size))
            np.save(p,x)
        vectors.append(np.load(p,allow_pickle=False))
        if r['pose']:
            seq=np.load(r['pose'],allow_pickle=False)
            if seq.shape!=(12,24) or not np.isfinite(seq).all():raise ValueError('Expected finite [12,24] pose array')
            poses.append(seq.ravel())
    inputs={'video':np.stack(vectors)}
    if poses:
        inputs['pose']=np.stack(poses)
        inputs['fusion']=np.column_stack((inputs['video'],inputs['pose']))
    report=benchmark(inputs,np.array([r['shot'] for r in rows]),np.array([r['split'] for r in rows]),args.out,model,revision)
    for k,v in report['results'].items():print(k,'test macro F1',round(v['macro_f1'],4))


if __name__=='__main__':main()
