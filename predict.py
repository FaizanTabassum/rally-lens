"""Infer from a pre-segmented, normalized hitter skeleton sequence."""
from pathlib import Path
import numpy as np

def classify(features, path):
    with np.load(path,allow_pickle=False) as weights:
        z=np.clip((features-weights['mean'])/weights['scale'],-8,8)
        layers=sum(name.startswith('w') for name in weights.files)
        for i in range(layers):
            z=z@weights[f'w{i}']+weights[f'b{i}']
            if i+1<layers: z=np.maximum(0,z)
        idx=(z.ravel()>0).astype(int) if z.shape[-1]==1 else np.argmax(z,axis=1)
        return weights['labels'][idx]

if __name__=='__main__':
    import argparse
    from train import features
    p=argparse.ArgumentParser()
    p.add_argument('joints',type=Path)
    p.add_argument('--player',choices=('top','bottom'),required=True)
    args=p.parse_args()
    a=np.load(args.joints,allow_pickle=False)[:,int(args.player=='bottom')]
    for target in ('stroke','backhand'):
        print(target,classify(features(a)[None],Path(__file__).parent/'artifacts'/f'{target}.npz')[0])
