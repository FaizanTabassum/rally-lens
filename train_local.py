"""Train a local quality-control model from manually reviewed pose sequences."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from predict import features


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--labels',type=Path,default=Path('data/local_labels.csv'))
    ap.add_argument('--poses',type=Path,default=Path('data/local_poses'))
    ap.add_argument('--out',type=Path,default=Path('artifacts/local_stroke.npz'))
    args=ap.parse_args()
    rows=[]
    with args.labels.open(newline='',encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row.get('reviewed','').lower()!='true' or not row.get('stroke'): continue
            pose_path=args.poses/(Path(row['video']).stem+'_joints.npy')
            if not pose_path.exists(): continue
            try: vector=features(np.load(pose_path,allow_pickle=False))
            except (ValueError, OSError): continue
            rows.append((vector,row['stroke'],row['video']))
    counts=Counter(r[1] for r in rows)
    if len(rows)<10 or len(counts)<2:
        raise SystemExit(f'Need at least 10 reviewed pose clips across 2 classes; found {len(rows)} clips, {len(counts)} classes.')
    X=np.stack([r[0] for r in rows]); y=np.asarray([r[1] for r in rows]); groups=np.asarray([r[2] for r in rows])
    split=GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42)
    train_i,test_i=next(split.split(X,y,groups))
    scale=StandardScaler().fit(X[train_i]); a=np.clip(scale.transform(X[train_i]),-8,8); b=np.clip(scale.transform(X[test_i]),-8,8)
    clf=MLPClassifier(hidden_layer_sizes=(128,64),max_iter=400,early_stopping=True,random_state=42,alpha=.1).fit(a,y[train_i])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    weights={f'w{i}':v for i,v in enumerate(clf.coefs_)}|{f'b{i}':v for i,v in enumerate(clf.intercepts_)}
    np.savez_compressed(args.out,labels=clf.classes_,mean=scale.mean_,scale=scale.scale_,**weights)
    print(f'Saved {args.out}; held-out video groups={len(set(groups[test_i]))}; {classification_report(y[test_i],clf.predict(b),zero_division=0)}')


if __name__=='__main__': main()
