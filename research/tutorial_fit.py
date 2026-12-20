"""Fit an isolated mobile candidate from reviewed 25 fps tutorial poses."""
import argparse
import json
from pathlib import Path

import numpy as np
from mobile_reviews import evaluate
from predict import pose_windows
from train_mobile import run, split, threadpool_limits


def extract(folder, model_path):
    """Regenerate per-frame landmarks from local masked clips."""
    import cv2
    from research.verify_windows import detector, target
    with detector(model_path) as model:
        for row in json.loads((folder/'contacts.json').read_text()):
            clip=folder/row['clip']
            cap=cv2.VideoCapture(str(clip))
            poses=[]
            previous=None
            try:
                if abs(cap.get(5)-25)>.01:
                    raise ValueError(f'Expected 25 fps: {clip}')
                while True:
                    ok,frame=cap.read()
                    if not ok:
                        break
                    previous=target(frame,model,previous,False)
                    poses.append(previous if previous is not None else np.zeros((33,3)))
            finally:
                cap.release()
            if len(poses)!=round(25*(row['end']-row['start'])):
                raise ValueError(f'Incomplete clip: {clip}')
            np.save(clip.with_suffix('.npy'),np.asarray(poses,dtype='f'))


def target_label(row):
    if row['shot']=='Serve':
        return {'High / long':'long serve','Low / short':'short serve'}.get(row['variation'])
    if row['demonstration']=='Cross net':
        return 'cross-net'
    return (row['shot'] or '').lower()


def prepare(folder, labels):
    examples, audit = [], {}
    for row in json.loads((folder/'contacts.json').read_text()):
        label = target_label(row)
        name = row['clip']
        if not label or label not in labels:
            audit[name] = 'outside classifier vocabulary'
            continue
        if row['status'] != 'observed' or not row['full_player']:
            audit[name] = 'uncertain contact or incomplete player'
            continue
        p = np.load(folder/Path(name).with_suffix('.npy'),allow_pickle=False)
        frame = row['clip_frame']
        if not 0<=frame<len(p) or p.shape[1:]!=(33,3) or not np.isfinite(p).all():
            raise ValueError(name)
        # Use only frames from the labeled demonstration, with no edge padding.
        segment = p[frame-12:frame+13] if frame>=12 else []
        if len(segment)!=25 or (segment[:,[11,12,23,24],2].min(1)>.4).mean()<.8:
            audit[name]='insufficient pose context'
            continue
        vectors = pose_windows(segment,12,25)
        if len(vectors)!=1:
            audit[name]='pose extraction failed'
            continue
        examples.append((vectors[0][:288].reshape(24,12).T,label,-1))
        audit[name]='included'
    if not examples:
        raise ValueError('No usable tutorial poses')
    return tuple(map(np.asarray,zip(*examples))), audit


def fit(folder):
    root = Path('data')
    cached = {}
    for name in ('train','val','test'):
        with np.load(root/(name+'.npz'),allow_pickle=False) as part:
            cached[name] = part['x'],part['y'],None,part['g']
    parts = split(cached,root)
    baseline = json.loads(Path('artifacts/mobile.json').read_text())
    extra,audit = prepare(folder,baseline['labels'])
    parts[0] = tuple(np.concatenate([a,b]) for a,b in zip(parts[0],extra))
    out = folder/'candidate'
    with threadpool_limits(2):
        model,_ = run(parts,out)
        scores = {key:evaluate(m,parts[-1]) for key,m in [('original',baseline),('candidate',model)]}
    scores.update(usage=audit,added=len(extra[0]),held_out=len(parts[-1][0]))
    (out/'comparison.json').write_text(json.dumps(scores,indent=2))
    print('Added',scores['added'],'test',scores['held_out'],scores['original']['accuracy'],scores['candidate']['accuracy'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--model',type=Path,help='Regenerate poses using a local Pose Landmarker task')
    args=parser.parse_args()
    if args.model:
        extract(args.folder,args.model)
    fit(args.folder)
