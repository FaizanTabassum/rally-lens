"""Regression checks for the local stroke model and conservative rally suggestions."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from research.shuttle_path import candidates
from predict import stroke_motion, logits
from research.auto_label import default_model, flight_hint, rally_hint, propose


def event(dy=6):
    return dict(y=120, slope=dy/np.hypot(10,dy), incoming=[(i,270+i,114+i) for i in range(7)],
                outgoing=[(6+i,300+10*i,120+dy*i) for i in range(8)])


def contact(top='drop', height=1.5, **override):
    row=dict(pose=top, pose_score=.65, alternatives={top:.65}, wrist_above_shoulder=.55,
             contact_above_shoulder=height, stroke='uncertain', racket=None, visibility=.95,
             timing_votes=2, source='tracknet', release=False)
    return {**row, **override}


class ShotTests(unittest.TestCase):
    def test_fast_and_slow_overhead(self):
        for speed, name in [(8,'drop'),(25,'smash')]:
            r=contact()
            r['stroke']=rally_hint(r,event(),40,speed,30)
            self.assertEqual(r['stroke'],'possible '+name)
            self.assertTrue(r['stroke_evidence'])
            self.assertFalse(propose(r)['reviewed'])
            self.assertEqual(propose(r)['status'],'review')
        self.assertEqual(rally_hint(contact(wrist_above_shoulder=-.1),event(),40,25,30),'uncertain')
        self.assertEqual(rally_hint(contact(),event(-7),40,25,30),'possible clear')

    def test_drive_needs_level_exit_and_pose_support(self):
        r=contact('drive',.15)
        self.assertEqual(rally_hint(r,event(1),40,16,30),'possible drive')
        self.assertEqual(rally_hint(r,event(1),40,5,30),'uncertain')
        self.assertEqual(rally_hint(r,event(9),40,16,30),'uncertain')
        self.assertEqual(rally_hint(contact('push',.15),event(1),40,16,30),'uncertain')
        self.assertEqual(rally_hint(dict(r,identity_warning='other player'),event(1),40,16,30),'uncertain')

    def test_net_shot_needs_gentle_exit(self):
        r=contact('net shot',.25,racket={'score':.85,'head_gap':.5,'delta_ms':0})
        self.assertEqual(rally_hint(r,event(-3),40,6,30),'possible net shot')
        self.assertEqual(rally_hint(r,event(-7),40,6,30),'uncertain')
        self.assertEqual(rally_hint(dict(r,racket=None),event(-3),40,6,30),'uncertain')
        self.assertEqual(rally_hint(r,event(-3),40,15,30),'uncertain')

    def test_jumps_and_missing_approach_veto_prior(self):
        r=contact('smash',stroke='possible smash')
        for ys in ([120,174,174,174],[120,135,153,140,110,120],[120,126]):
            e=event()
            e['outgoing']=[(i,300,y) for i,y in enumerate(ys)]
            self.assertEqual(rally_hint(r,e,40,33,30),'uncertain')
        self.assertEqual(rally_hint(r,dict(event(),incoming=[]),40,33,30),'uncertain')

    def test_gap_requires_corresponding_tracks_and_no_cut(self):
        peaks=np.full((90,3),[np.nan,np.nan,0.])
        peaks[32:41]=[[180,120+10*i,.88] for i in range(9)]
        peaks[41]=[180,210,.32]
        peaks[46:48]=[[230,110,.85],[237,96,.83]]
        marks=np.array([[43,202,166,6,8,100.]])
        def detect(points, cuts=()):
            return [e for e in candidates(peaks,30,cuts,points)[2] if e['source']=='return-gap']
        self.assertEqual([e['frame'] for e in detect(marks)],[41])
        self.assertFalse(detect(marks,[43]))
        self.assertFalse(detect(marks[:0]))
        self.assertFalse(detect(marks+[0,70,0,0,0,0]))
        peaks[47,1]=130
        self.assertFalse(detect(marks))

    def test_faint_return_needs_racket_and_stays_unreviewed(self):
        p=np.zeros((33,3))
        p[11:13]=[300,160,.9]
        p[23:25]=[300,200,.9]
        e=dict(source='return-gap',pixels_per_second=1050,slope=-.95,y=200,dy=-90,
               incoming=[(i,300,100+10*i) for i in range(11)])
        r=contact('lift',-1,source='return-gap',pose_score=.93,wrist_distance=.82)
        self.assertEqual(flight_hint(r,e,[p]*7,3,30),'uncertain')
        r['racket']=dict(score=.81,hand='right',head_gap=.65,delta_ms=33)
        r['stroke']=flight_hint(r,e,[p]*7,3,30)
        self.assertEqual(r['stroke'],'possible lift')
        self.assertFalse(r['release'])
        self.assertEqual(propose(r)['status'],'review')
        self.assertFalse(propose(dict(r,identity_warning='wrong player'))['shot'])

    def test_high_serve_requires_rise(self):
        p=np.zeros((33,3))
        p[11:13]=[300,160,.9]
        p[23:25]=[300,200,.9]
        r=contact('long serve',-1,wrist_distance=.8,pose_score=.92)
        e=dict(source='tracknet',pixels_per_second=600,slope=-.7,y=200,dy=-45,
               incoming=[(i,300,180+4*i) for i in range(6)])
        for dy,name in [(5,'serve'),(12,'long serve')]:
            e['outgoing']=[(5+i,300+i*4,200-dy*i) for i in range(8)]
            self.assertEqual(flight_hint(r,e,[p]*7,3,30),'possible '+name)

    def test_model_fallback(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            self.assertEqual(default_model(root),root/'artifacts/mobile.json')
            temporal=root/'data/temporal-mobile/candidate/mobile.json'
            temporal.parent.mkdir(parents=True)
            temporal.touch()
            self.assertEqual(default_model(root),temporal)
            dest=root/'data/strokes/current.json'
            dest.parent.mkdir(parents=True)
            dest.touch()
            self.assertEqual(default_model(root),dest)

    def test_motion_uses_time_and_ensemble_bias(self):
        x=np.zeros((2,12,24),dtype=np.float32)
        x[0,:,8]=np.arange(12)*.1
        motion=stroke_motion(x)
        np.testing.assert_allclose(motion[0,:,-2],.1,atol=1e-6)
        self.assertFalse(motion[1].any())
        def member(n,b):
            head=[np.zeros((12*n,2)),b]
            return dict(kind='tcn',motion=n!=24,mean=np.zeros(n),scale=np.ones(n),members=[[head]])
        model=dict(kind='strokes',models=[member(24,[1,0]),member(motion.shape[2],[0,3])],bias=[.2,.1])
        np.testing.assert_allclose(logits(model,x),[[.7,1.6]]*2)


if __name__=='__main__':
    unittest.main()
