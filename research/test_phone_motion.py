"""Check compatibility of mixed pose and arm-motion networks in the phone runtime."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from predict import stroke_motion
from research.phone_motion import select
from research.temporal_mobile import train
from research.verify_mobile import parity


class MotionTests(unittest.TestCase):
    def test_mixed_ensemble_matches_javascript(self):
        x = np.random.default_rng(27).normal(size=(16, 12, 24)).astype('f')
        y = np.array(['smash', 'drop']*8)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            members = []
            for motion in (False, True):
                split = (stroke_motion(x) if motion else x, y, None)
                train([split]*3, folder, epochs=1, width=8)
                member = json.loads((folder/'mobile.json').read_text())
                members.append(dict(member, motion=motion))
            model = dict(kind='strokes', models=members, bias=[.1, -.1],
                         temperature=1.12, labels=members[0]['labels'])
            path = folder/'ensemble.json'
            path.write_text(json.dumps(model))
            self.assertEqual(parity(path, x), len(x))

    def test_reject_mismatched_feature_count(self):
        bad = dict(kind='tcn', motion=True, labels=['drop','smash'], mean=[0]*24)
        with self.assertRaises(ValueError):
            select({'arms':bad}, (None,None,None), np.ones(2))
