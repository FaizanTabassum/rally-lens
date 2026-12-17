import unittest,json,subprocess,tempfile
from pathlib import Path
import numpy as np
from mobile_reviews import load,partition,evaluate,BASE
from train_mobile import design,forward

class MobileTest(unittest.TestCase):
    def test_mobile(self):
        model=json.loads(BASE.read_text())
        x=np.random.default_rng(4).normal(0,.2,(10,12,24))
        z=forward(design(np.clip((x-model['mean'])/model['scale'],-6,6),model['kind']),*map(np.array,model['params']))[1]
        e=np.exp(z-z.max(1,keepdims=True))
        script="""const N=require('./android/assets/classify'),n=new N(require('./artifacts/mobile.json'));
        console.log(JSON.stringify(JSON.parse(require('fs').readFileSync(0)).map(r=>n.predict(r))))"""
        result=json.loads(subprocess.check_output(['node','-e',script],input=json.dumps(x.tolist()).encode()))
        np.testing.assert_allclose([r['score'] for r in result],e.max(1)/e.sum(1))
        self.assertEqual([r['top'] for r in result],np.array(model['labels'])[z.argmax(1)].tolist())

    def test_split(self):
        labels=json.loads(BASE.read_text())['labels']
        with tempfile.TemporaryDirectory() as root:
            folder=Path(root)
            for i in range(51):
                group=1700000000000+i//10
                name=f'{group}-{i}'
                row=dict(id=name,match=group,shot=labels[i%2] if i<50 else 'unsure',seq=np.zeros((12,24)).tolist())
                (folder/(name+'.json')).write_text(json.dumps(row))
            rows=load(folder,labels)
            self.assertEqual(len(rows),50)
            train,test=partition(rows)
            self.assertFalse(set(train[2])&set(test[2]))
            self.assertEqual(len(test[0]),20)
            with self.assertRaises(ValueError):partition({})
