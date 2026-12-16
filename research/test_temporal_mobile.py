import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch import nn

from predict import logits
from research.temporal_mobile import Block, motion_windows, train
from research.verify_mobile import parity


class TemporalTest(unittest.TestCase):
    def test_motion_archives(self):
        self.assertIsNone(motion_windows([]))
        with TemporaryDirectory() as folder:
            a, b = Path(folder)/'a.npz', Path(folder)/'b.npz'
            x = np.arange(3*12*24, dtype='f').reshape(3,12,24)
            np.savez(a, x=x)
            np.savez(b, x=x[None])
            np.testing.assert_array_equal(motion_windows([a,b]), np.vstack([x,x[1:2]]))
            np.savez(b, x=x, y=[0,1,1])
            with self.assertRaises(ValueError):
                motion_windows([b])
            np.savez(b, x=x[:,:11])
            with self.assertRaises(ValueError):
                motion_windows([b])

    def test_unlabelled_motion_updates_encoder_without_changing_phone_format(self):
        gen = np.random.default_rng(32)
        x = gen.normal(size=(16,12,24)).astype('f')
        parts = [(x,np.array(['clear','lift']*8),None)]*3
        with TemporaryDirectory() as d:
            path = Path(d)
            models = []
            for motion in (x[:4],x[4:8]):
                train(parts,path,width=8,epochs=1,motion=motion)
                model = json.loads((path/'mobile.json').read_text())
                np.testing.assert_allclose(logits(model,x),np.load(path/'validation_logits.npy'),atol=1e-5)
                self.assertEqual(model['labels'],['clear','lift'])
                self.assertEqual(parity(path/'mobile.json',x),len(x))
                models.append(model)
            self.assertNotEqual(models[0]['members'][0][0],models[1]['members'][0][0])
            for bad in [x[:0],x[:,:11],np.full_like(x,np.nan)]:
                with self.assertRaises(ValueError):
                    train(parts,path,width=8,epochs=1,motion=bad)

    def test_folded_layers_match_torch_and_phone(self):
        torch.manual_seed(9)
        x = torch.randn(4,12,24)
        model = dict(kind='tcn',labels=['a','b','c'],mean=[0]*24,scale=[1]*24,members=[])
        expected = []
        for _ in range(2):
            net = nn.Sequential(Block(24,8,.1),Block(8,8,.2),Block(8,8,.3),nn.Flatten(),nn.Linear(48,3))
            net(x)
            net.eval()
            with torch.no_grad():
                expected.append(net(x).numpy())
                layers = [b.fold() for b in net[:3]] + [(net[-1].weight.T,net[-1].bias)]
                model['members'].append([[w.tolist(),b.tolist()] for w,b in layers])
        np.testing.assert_allclose(logits(model,x.numpy()),np.mean(expected,axis=0),atol=1e-6)
        with TemporaryDirectory() as d:
            p = Path(d)/'mobile.json'
            p.write_text(json.dumps(model))
            self.assertEqual(parity(p,x.numpy()),4)
