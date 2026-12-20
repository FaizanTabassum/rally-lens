"""Check phone scores against NumPy for every held-out shot."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.special import softmax
from predict import logits


def parity(path, x):
    m = json.loads(path.read_text())
    probs = softmax(logits(m, x), axis=1)
    script = """
    const Net=require('./android/assets/classify'),fs=require('node:fs')
    const n=new Net(JSON.parse(fs.readFileSync(process.argv[1],'utf8')))
    const rows=JSON.parse(fs.readFileSync(0,'utf8'))
    console.log(JSON.stringify(rows.map(r=>n.predict(r))))
    """
    result = json.loads(subprocess.check_output(['node','-e',script,str(path)],
                                              input=json.dumps(x.tolist()).encode()))
    labels = np.asarray(m['labels'])[probs.argmax(1)]
    np.testing.assert_array_equal([r['top'] for r in result], labels)
    np.testing.assert_allclose([r['score'] for r in result], probs.max(1), atol=1e-7)
    np.testing.assert_array_equal([r['shot'] for r in result],
                                  np.where(probs.max(1) >= .7, labels, 'unsure'))
    top2 = np.argsort(-probs, axis=1, kind='stable')[:,:2]
    np.testing.assert_array_equal([[v['shot'] for v in r['ranked']] for r in result],
                                  np.asarray(m['labels'])[top2])
    np.testing.assert_allclose([[v['score'] for v in r['ranked']] for r in result],
                               np.take_along_axis(probs, top2, axis=1), atol=1e-7)
    return len(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    args = parser.parse_args()
    from research.temporal_mobile import dataset
    print(parity(args.model, dataset(Path('data'))[-1][0]), 'passed')
