"""Train two pose-only classifiers on match-disjoint ShuttleSet clips."""
from pathlib import Path
import argparse
import csv
import io
import json
import re
import zipfile
from collections import Counter
import numpy as np
from sklearn.linear_model import RidgeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from threadpoolctl import threadpool_limits

FAMILY = {
    '切球':'drop','過度切球':'drop','過渡切球':'drop','勾球':'cross-net','平球':'drive',
    '後場抽平球':'drive','防守回抽':'drive','挑球':'lift','防守回挑':'lift','推球':'push',
    '撲球':'net kill','擋小球':'block','放小球':'net shot','殺球':'smash','點扣':'smash',
    '發短球':'short serve','發長球':'long serve','長球':'clear'
}

def features(pose):
    """One hitter, COCO order, image-plane x/y in bounding-box-diagonal units."""
    joints = np.asarray(pose, dtype=np.float32)[:,5:17]
    good = np.isfinite(joints).all(axis=(1,2)) & (np.ptp(joints[:,:,1], axis=1) > .04)
    if len(joints) < 3 or good.mean() < .6:
        raise ValueError('Insufficient visible pose')
    joints = joints - joints[:,6:8].mean(axis=1, keepdims=True)
    joints = joints.reshape(len(joints), -1)
    query = np.linspace(0,len(joints)-1,12)
    seq = np.stack([np.interp(query, np.flatnonzero(good), col[good]) for col in joints.T])
    return np.concatenate([seq.ravel(),np.diff(seq,axis=1).ravel()]).astype('float32')

def annotations(path):
    result = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            m = re.fullmatch(r'shuttleset/(\d+)_set(\d+)\.csv',name)
            if not m: continue
            for r in csv.DictReader(io.StringIO(z.read(name).decode('utf-8-sig'))):
                try: key = (*map(int,m.groups()), int(float(r['rally'])), int(float(r['ball_round'])))
                except ValueError: continue
                label = (FAMILY.get(r['type']), 'backhand' if r['backhand'] in ('1','1.0') else 'unmarked')
                result[key] = label if key not in result else None
    return result

def read_data(root):
    table = annotations(root/'labels.zip')
    data, skipped = {}, Counter()
    for part in ['train','val','test']:
        rows = []
        for path in sorted((root/'dataset_npy'/part).glob('*/*_joints.npy')):
            parts = path.parent.name.split('_',1)
            if len(parts)!=2 or parts[1] not in FAMILY:
                skipped['unknown class']+=1
                continue
            side, raw = parts
            key = tuple(map(int,path.stem.split('_')[:4]))
            joint = np.load(path,allow_pickle=False)[:,{'Top':0,'Bottom':1}[side]]
            try: vector=features(joint)
            except ValueError:
                skipped['low pose coverage']+=1
                continue
            family=FAMILY[raw]
            record=table.get(key)
            hand=record[1] if record and record[0]==family else ''
            rows.append((vector,family,hand,key[0]))
        data[part]=tuple(np.asarray(v) for v in zip(*rows))
    groups=[set(v[3]) for v in data.values()]
    assert not any(groups[a]&groups[b] for a,b in [(0,1),(0,2),(1,2)])
    return data,dict(skipped)

def train(data, target, out):
    splits=[]
    for x,stroke,hand,groups in data.values():
        y=stroke if target=='stroke' else hand
        use=y!=''
        splits.append((x[use],y[use],groups[use]))
    (x,y,_),(vx,vy,_),(tx,ty,group)=splits
    scale=StandardScaler().fit(x)
    x,vx,tx=[np.clip(scale.transform(z),-8,8) for z in (x,vx,tx)]
    labels=np.unique(y)
    ridge=RidgeClassifier(alpha=100).fit(x,y)
    best=f1_score(vy,ridge.predict(vx),average='macro')
    kind='ridge'
    weights={'w0':ridge.coef_.T,'b0':np.asarray(ridge.intercept_)}
    scores={'ridge':float(best)}
    mlp=MLPClassifier(hidden_layer_sizes=(128,64),batch_size=256,random_state=42,alpha=.1)
    for epoch in range(1,26):
        mlp.partial_fit(x,y,classes=labels)
        score=f1_score(vy,mlp.predict(vx),average='macro')
        scores[f'mlp_epoch_{epoch}']=float(score)
        if score>best:
            best,kind=score,f'mlp_epoch_{epoch}'
            weights={f'{prefix}{i}':a.copy() for prefix,arr in [('w',mlp.coefs_),('b',mlp.intercepts_)] for i,a in enumerate(arr)}
    np.savez_compressed(out/f'{target}.npz',labels=labels,mean=scale.mean_,scale=scale.scale_,**weights)
    from predict import classify
    raw=data['test'][0][data['test'][2]!=''] if target=='backhand' else data['test'][0]
    pred=classify(raw,out/f'{target}.npz')
    return dict(selected=kind,validation_macro_f1=float(best),validation_candidates=scores,
        test_accuracy=accuracy_score(ty,pred),test_macro_f1=f1_score(ty,pred,average='macro'),
        majority_baseline=float(np.mean(ty==Counter(y).most_common(1)[0][0])),
        report=classification_report(ty,pred,output_dict=True,zero_division=0),
        classes=labels.tolist(),confusion_matrix=confusion_matrix(ty,pred,labels=labels).tolist(),
        splits=[dict(clips=len(s[1]),matches=np.unique(s[2]).tolist()) for s in splits],
        per_match_accuracy={str(k):float(np.mean(pred[group==k]==ty[group==k])) for k in np.unique(group)})

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,default=Path('data'))
    ap.add_argument('--out',type=Path,default=Path('artifacts'))
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    data,skipped=read_data(args.data)
    with threadpool_limits(limits=3):
        results={'skipped':skipped}
        for target in ['stroke','backhand']:
            results[target]=train(data,target,args.out)
            print(target,results[target]['test_accuracy'],flush=True)
        (args.out/'metrics.json').write_text(json.dumps(results,indent=2))
