import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from research.auto_label import evidence, associate, flight_hint, propose, save_review
from research.rackets import decode
from research.shuttle_path import candidates, dense_path, trajectories_net, colour_bridges
from research.vision_scan import peaks, scan


def body():
    p = np.zeros((33, 3))
    p[11:13] = [300, 160, .9]
    p[23:25] = [300, 200, .9]
    p[16] = [300, 150, .95]
    return p


class Tracking(unittest.TestCase):
    def test_heatmap_never_invents_a_missing_shuttle(self):
        heat = np.zeros((40, 60), 'f')
        self.assertTrue(np.isnan(peaks(heat)[:2]).all())
        heat[15, 36:38] = .9
        np.testing.assert_allclose(peaks(heat), [36.5, 15, .9], atol=1e-6)

    def test_link_short_gaps_and_skip_outliers(self):
        peaks = np.array([[10*i, 60, .88] for i in range(25)])
        peaks[6, 0] = 600
        peaks[11:13, 2] = .1
        peaks[17:21, 2] = .1
        lines = list(trajectories_net(peaks, 30, []))
        self.assertEqual(len(lines), 1)
        path = dense_path(lines, 30)
        self.assertEqual(path[6], (60, 60, True))
        self.assertTrue(path[12][2])
        self.assertFalse(path[13][2])
        self.assertNotIn(19, path)

    def test_reversal_is_one_contact_unless_camera_cut(self):
        series = np.array([[100+6*abs(i-40), 180-8*abs(i-40), .89] for i in range(81)])
        empty = np.zeros((0,6))
        _,_,events = candidates(series,30,[],empty)
        self.assertEqual([e['frame'] for e in events],[40])
        paths,_,events = candidates(series,30,[40],empty)
        self.assertEqual(len(paths), 2)
        self.assertFalse(events)
        self.assertFalse(list(trajectories_net(np.tile([30,25,1],(15,1)),30,[])))

    def test_colour_bridge_requires_an_aligned_exit(self):
        approach = [(i,120,180+5*i) for i in range(6)]
        exit = [(i,120+12*(i-5),205-8*(i-5)) for i in range(8,14)]
        self.assertEqual([e['frame'] for e in colour_bridges([approach,exit],30)],[5])
        self.assertFalse(list(colour_bridges([approach,[(i,x+100,y) for i,x,y in exit]],30)))

    def test_cached_scan_refuses_changed_interval(self):
        with TemporaryDirectory() as d:
            video=Path(d)/'video.mp4'
            video.touch()
            dest=Path(d)/'scan.npz'
            class Tracker:
                def predict(self,images):
                    return np.tile([10.,30.,.99],(len(images),1))
            with patch('research.vision_scan.metadata',return_value=(60,30,640)), \
                 patch('research.vision_scan.frames',return_value=[np.zeros((20,20,3),'uint8')]*8) as decode_frames:
                scan(video,dest,2.,1.,tracker=Tracker())
                scan(video,dest,2.,1.,tracker=Tracker())
                self.assertEqual(decode_frames.call_count,1)
                with self.assertRaisesRegex(ValueError,'another video or interval'):
                    scan(video,dest,4.,1.,tracker=Tracker())


class Contact(unittest.TestCase):
    def test_boxes_and_suppression(self):
        outputs = []
        for _ in range(3):
            outputs.extend([np.zeros((1,1,12,12),'f'), np.full((1,4,12,12),18,'f')])
        outputs[0][0,0,4,4:6]=[.86,.83]
        found=decode(outputs,1.,100,100,.30)
        self.assertEqual(len(found),1)
        self.assertEqual(found[0][0],[14.,14.,36.,36.])

    def test_grip_view_is_shifted_once(self):
        class MockNet:
            def detect(self,crop,threshold):
                h,w=crop.shape[:2]
                center=np.array([w//2,h//2])
                pts=center+np.array([[0,-11],[0,11],[0,45],[-8,0],[8,0]],float)
                yield dict(score=.92,length=56.,radius=11.,points=pts,
                           head=center,grip=pts[2])
        clip=[np.zeros((540,960,3),'uint8')]*7
        match=evidence(clip,[body()]*7,1,30,dict(x=300,y=120),MockNet())
        self.assertEqual(match['hand'],'right')
        self.assertEqual(match['points'][2],[300.,150.])
        self.assertEqual(match['delta_ms'],0)

    def test_other_racket_not_proof(self):
        item=dict(length=40,grip=np.array([100,150]),head=np.array([300,120]),radius=8)
        self.assertIsNone(associate(item,body(),np.array([300,120])))
        item['grip']=np.array([300,150])
        self.assertIsNone(associate(item,body(),np.array([325,160])))

    def test_ambiguous_player_and_missing_racket(self):
        r=dict(pose='smash',stroke='possible smash',pose_score=.89,visibility=.9,
               timing_votes=3,source='tracknet',racket=None,release=False)
        self.assertEqual(propose(r)['status'],'review')
        r['racket']=dict(head_gap=1,score=.75,delta_ms=0)
        a=propose(r)
        self.assertEqual((a['status'],a['shot'],a['variation'],a['reviewed']),('draft','Smash','',False))
        r['identity_warning']='Partner'
        self.assertEqual(propose(r)['shot'],'')

    def test_release_and_flight(self):
        row=dict(pose='short serve',pose_score=.8,wrist_distance=.8,stroke='possible short serve',
                 contact_above_shoulder=-1,source='tracknet',racket=None)
        e=dict(source='tracknet',pixels_per_second=600,slope=-.6,y=200,dy=-45,
               incoming=[(i,300,180+4*i) for i in range(6)])
        self.assertEqual(flight_hint(row,e,[body()]*7,3,30),'possible short serve')
        e['incoming'].insert(0,(-2,250,123))
        self.assertEqual(flight_hint(row,e,[body()]*7,3,30),'uncertain')

    def test_machine_labels_never_overwrite_review(self):
        with TemporaryDirectory() as d:
            p=Path(d)
            (p/'visual-review.json').write_text('[]')
            s=dict(navy=False,sample_rate=30.,fps=60.,frames=120,seconds=4.,start=5.,
                   observed=50,interpolated=1)
            row=dict(pose='drop',pose_score=.82,timing_votes=2,visibility=.8,source='tracknet',
                     identity_warning='',racket=None,frame=60,t=7.,stroke='possible drop',
                     flight='descending',alternatives={},shuttle_xy=[125,100],release=False,
                     exit_speed_px_s=450)
            row['automatic']=propose(row)
            save_review(p/'Match & <A>.mp4',p,s,[row])
            self.assertEqual((p/'visual-review.json').read_text(),'[]')
            self.assertFalse(json.loads((p/'auto-labels.json').read_text())[0]['reviewed'])
            page=(p/'review.html').read_text()
            self.assertIn('Use suggestion',page)
            self.assertIn('data-auto="Drop"',page)
            self.assertNotIn('<A>',page)


if __name__=='__main__':
    unittest.main()
