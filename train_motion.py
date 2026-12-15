"""Train on labelled overhead families only, preserving the original match splits."""
import argparse
import json
from pathlib import Path
import numpy as np
from motion import augment
from train import read_data, train, threadpool_limits

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path, default=Path('artifacts'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data, _ = read_data(args.data)
    subset = {}
    for split, arrays in data.items():
        keep = np.isin(arrays[1], ['clear','drop','smash'])
        subset[split] = tuple(a[keep] for a in arrays)
        subset[split] = (augment(subset[split][0]), *subset[split][1:])
    with threadpool_limits(limits=3):
        report = train(subset, 'motion', args.out)
    (args.out/'motion_metrics.json').write_text(json.dumps(report,indent=2))
    print(report['selected'],report['test_accuracy'],report['test_macro_f1'])
