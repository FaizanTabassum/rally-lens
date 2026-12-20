"""Regression checks for independent camera windows and the packaged phone ensemble."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from research import court_returns as cr, match_contacts as mc, phone_returns as phone
from research.temporal_mobile import train, vary_view
from research.verify_mobile import parity


class CameraTests(unittest.TestCase):
    def test_view_changes_geometry_consistently_over_time(self):
        x = torch.randn(6, 1, 24).repeat(1, 12, 1)
        y = vary_view(x)
        self.assertEqual(x.shape, y.shape)
        torch.testing.assert_close(y[:, 0], y[:, -1])
        self.assertFalse(torch.equal(x,y))

    def test_bad_distillation_targets(self):
        x = np.ones((4,12,24),'f')
        parts = [(x,np.array(['a','b']*2),None)]*3
        for value in [np.ones((4,2)), np.ones((4,1)), np.full((4,2),np.nan)]:
            with self.assertRaises(ValueError):
                train(parts, None, epochs=1, soft_targets=value)

    def test_phone_export_with_temperature_and_multiple_normalizations(self):
        x = np.random.default_rng(1).normal(size=(14,12,24)).astype('f')
        y = np.array(['push','block']*7)
        split = (x,y,None)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            train([split]*3,folder,epochs=1,width=8,camera=True,soft_targets=np.full((14,2),.5))
            path = folder/'mobile.json'
            m = json.loads(path.read_text())
            alt = dict(m,mean=[0.]*24)
            ensemble = dict(kind='strokes',models=[m,alt],bias=[-.2,.1],
                            temperature=1.2,labels=m['labels'])
            path.write_text(json.dumps(ensemble))
            self.assertEqual(parity(path,x), len(x))

    def test_disallow_incompatible_members(self):
        model = dict(labels=['drop','lift'],kind='tcn',mean=[1]*52)
        with self.assertRaises(ValueError):
            phone.select({'preview':model},(None,None,None),np.ones(2))

    def test_path_window_stops_at_next_shot_and_handles_missing_samples(self):
        path = np.arange(200,dtype=float).reshape(100,2)
        a = cr.segment(path,10,1,.25,1)
        path[26:] = 10000
        self.assertEqual(a,cr.segment(path,10,1,.25,1))
        path[11:21] = np.nan
        self.assertEqual(cr.segment(path,10,1,.25,1),[0.]*len(a))

    def test_shot_label_cannot_enter_features(self):
        scan = dict(times=np.arange(60)/30,peaks=np.tile([222.,141.,.95],(60,1)),cuts=[])
        clip = mc.features(scan,None,False,intro_seconds=0)
        row = dict(frame60=57,rally=1,seconds=.95,side='near',shot='push')
        a = cr.features(clip,[row],0)
        np.testing.assert_array_equal(a,cr.features(clip,[dict(row,shot='block')],0))
        self.assertTrue(np.isfinite(a).all())

    def test_alternative_never_replaces_original(self):
        rows = [dict(hint='serve',opener=True), dict(hint='net',opener=False)]
        for cutoff, expected in [(.4,'net'),(.25,'block')]:
            updated = cr.review(rows,None,None,cutoff,votes={1:('block',.35)})
            self.assertEqual([e['trial'] for e in updated], ['serve',expected])
            self.assertEqual(updated[1]['hint'],'net')
            self.assertNotIn('trial',rows[1])

    def test_count_missed_and_wrong_side_only_once(self):
        refs = [dict(seconds=1.,side='near',shot='drop'),dict(seconds=1.6,side='far',shot='clear'),
                dict(seconds=2.,side='far',shot='unknown')]
        events = [dict(seconds=1.,side='near',hint='drop'),dict(seconds=1.6,side='near',hint='clear')]
        scores = cr.metrics(cr.paired(refs,events),'hint')
        self.assertEqual((scores['correct'],scores['eligible']),(1,2))


if __name__ == '__main__':
    unittest.main()
