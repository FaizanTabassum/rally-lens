"""Single-recording diagnostic only. No cross-match or stroke-family claims."""
import argparse,json,sqlite3
from pathlib import Path
import numpy as np
from research.probe import Encoder,clip,benchmark


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('trainer/private'))
    parser.add_argument('--source',default='session180')
    parser.add_argument('--local',type=Path)
    parser.add_argument('--out',type=Path,default=Path('data/pilot'))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    video=args.root/'videos'/(args.source+'.mp4')
    with sqlite3.connect((args.root/'answers.sqlite').resolve().as_uri()+'?mode=ro',uri=True) as db:
        rows=sorted((json.loads(a) for a, in db.execute('SELECT answer FROM answers')),key=lambda r:r['t'])
    with np.load(video.with_suffix('.npz'),allow_pickle=False) as data:
        fps=float(data['fps']);poses=data['poses']
    model=Encoder(args.local)
    x=[];v=[];labels=[];splits=[]
    videos=[];all_y=[];all_split=[]
    for row in rows:
        if row['source']!=args.source or row['player']!='Near' or row['shot'] not in ('Hit','Serve','Pickup','No hit'):continue
        t=float(row['t'])
        if min(abs(t-90),abs(t-140))<=.5:continue
        split='train' if t<90 else 'val' if t<140 else 'test'
        feature=model(clip(video,t,(.1,.3,.9,1)))
        videos.append(feature);all_y.append(row['shot']);all_split.append(split)
        q=poses[np.rint((np.linspace(-.5,.5,12)+t)*fps).astype(int)]
        if not np.isfinite(q).all():continue
        j=q[:,[11,12,13,14,15,16,23,24,25,26,27,28],:2]
        size=np.linalg.norm(np.ptp(j,axis=1),axis=1)
        if min(size)<2:continue
        seq=(j-j[:,6:8].mean(1,keepdims=True))/size[:,None,None]
        v.append(feature);x.append(seq.ravel())
        labels.append(row['shot']);splits.append(split)
        print(len(labels),t,flush=True)
    benchmark({'video':np.stack(videos)},np.array(all_y),np.array(all_split),args.out/'all')
    features=dict(video=np.stack(v),pose=np.stack(x),fusion=np.column_stack([v,x]))
    np.savez(args.out/'pilot.npz',**features,y=labels,split=splits)
    report=benchmark(features,np.array(labels),np.array(splits),args.out)
    print(report['counts'],[(k,v['macro_f1']) for k,v in report['results'].items()])


if __name__=='__main__':main()
