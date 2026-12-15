"""Choose a blend by validation macro F1, then evaluate on disjoint matches."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from train import read_data
from motion import augment
from predict import probabilities


def scores(arrays, root):
    x, y = arrays[:2]
    mask = np.isin(y, ['clear','drop','smash'])
    x = x[mask]
    labels, base = probabilities(x, root/'overhead.npz')
    other, motion = probabilities(augment(x), root/'motion.npz')
    np.testing.assert_array_equal(labels, other)
    return y[mask], labels, base, motion


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path, default=Path('artifacts'))
    args = parser.parse_args()
    data, _ = read_data(args.data)
    y, labels, base, motion = scores(data['val'], args.out)
    validation = {}
    for w in (0.,.25,.5,.75,1.):
        pred = labels[np.argmax((1-w)*base+w*motion,axis=1)]
        validation[w] = float(f1_score(y,pred,average='macro'))
    w = max(validation,key=validation.get)
    y, labels, base, motion = scores(data['test'],args.out)
    pred = labels[np.argmax((1-w)*base+w*motion,axis=1)]
    result = dict(validation_macro_f1=validation,motion_weight=w,test_size=len(y),
                  accuracy=float(accuracy_score(y,pred)),
                  macro_f1=float(f1_score(y,pred,average='macro')))
    print(result)
    (args.out/'blend.json').write_text(json.dumps(result,indent=2))
