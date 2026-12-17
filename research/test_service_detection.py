"""Serve regression cases with synthetic, position-independent trajectories."""
import unittest
from unittest.mock import patch

import numpy as np

from research.auto_label import flight_hint, propose, recover_server, server_anchor
from research.service import release_events, release_paths, free_hand_release, interrupted_launches
from research.shuttle_path import candidates


def person(x=240):
    p=np.zeros((33,3))
    p[11:13]=[x,160,1.]
    p[23:25]=[x,200,1.]
    p[15]=[260,176,1.]
    return p


def falling():
    return [(40+j,260+j,175+y) for j,y in enumerate((0,1,2,4,7,11,16,22,29))]


def event():
    return dict(frame=48,x=268,y=204,source='tracknet',slope=-.74,dy=-45,
                pixels_per_second=520,incoming=[(46,528,166),(47,528,166),(48,268,204)])


class Release(unittest.TestCase):
    def test_match_drop_to_contact_despite_tracker_jump(self):
        e=event()
        release_paths([e],[falling()],30)
        self.assertEqual(e['incoming'],falling())
        self.assertEqual(e['release_path'],falling())

    def test_ignore_unrelated_drops_and_incoming_rally(self):
        for path in (
            [(t-6,x,y) for t,x,y in falling()],
            [(t,x-60,y) for t,x,y in falling()],
            [(t,x,204-(48-t)*6) for t,x,y in falling()],
            [(t,x,204) for t,x,y in falling()],
            [(t,x,204+(48-t)*4) for t,x,y in falling()],
        ):
            e=event()
            release_paths([e],[path],30)
            self.assertNotIn('release_path',e)
            self.assertEqual(len(e['incoming']),3)

    def test_moderate_occlusion_during_release(self):
        # Two missing frames before and one after contact.
        points=np.array([[t,100+t,180+dy,6,5,100] for t,dy in
                         [(1,0),(2,2),(3,4),(4,7),(5,10),(6,15),(9,37)]])
        arc=[(11+i,134+11*i,180-14*i) for i in range(9)]
        found=list(release_events(points,[arc],[],30))
        self.assertEqual([e['frame'] for e in found],[9])
        self.assertFalse(list(release_events(points[:-2], [arc], [], 30)))
        off_axis=[(t,146+1*(t-11),215-12*(t-11)) for t,_,_ in arc]
        self.assertFalse(list(release_events(points,[off_axis],[],30)))

    def test_prefer_release_over_late_reacquisition(self):
        incoming=np.array([[t+30,100+t,180+dy,6,5,100] for t,dy in
                           [(1,0),(2,2),(3,4),(4,7),(5,10),(6,15),(9,37)]])
        # A disconnected yellow launch and a stationary background peak.
        arc=np.array([[42+i,134+10*i,180-13*i,5,5,100] for i in range(10)])
        heat=np.zeros((90,3))
        heat[32:42]=[236,172,.9]
        heat[42:52,:2]=arc[:,1:3]
        heat[42:52,2]=.9
        yellow=np.vstack([incoming,arc])
        _,_,events=candidates(heat,30,[],yellow)
        self.assertEqual([(r['frame'],r['source']) for r in events],[(39,'release')])
        self.assertFalse(candidates(heat,30,[40],yellow)[2])

    def test_step_requires_two_wrist_samples_and_matched_racket(self):
        poses=[person() for _ in range(21)]
        racket=dict(hand='right',head_gap=1.,score=.71,delta_ms=33)
        def check(r):
            return free_hand_release(falling(),48,30,poses,10,15,r,40)
        self.assertTrue(check(racket))
        self.assertFalse(check(dict(racket,hand='left')))
        self.assertFalse(check(dict(racket,delta_ms=100)))
        self.assertFalse(check(None))
        poses[7][15,2]=poses[8][15,2]=0
        self.assertFalse(check(racket))

    def test_moving_player_requires_independent_evidence(self):
        poses=[person(230+4*i) for i in range(21)]
        row=dict(pose='lift',pose_rate=15,pose_score=.54,stroke='uncertain',
                 wrist_distance=.7,contact_above_shoulder=-1,source='tracknet',
                 racket=dict(hand='right',head_gap=1.,score=.75,delta_ms=33))
        e=event()
        release_paths([e],[falling()],30)
        self.assertEqual(flight_hint(row,e,poses,10,30),'possible serve')
        self.assertEqual(row['release_evidence'],'free wrist and racket')
        row['racket']=None
        self.assertEqual(flight_hint(row,e,poses,10,30),'possible lift')
        self.assertFalse(row['release'])

    @patch('research.auto_label.target')
    def test_recheck_actual_contact_frame_and_position(self,detect):
        img=np.zeros((540,960,3),'uint8')
        poses=[person(),person(),None,person(),person()]
        def find(frame,model,prev,navy):
            return prev
        detect.side_effect=find
        self.assertIsNone(recover_server(img,poses,None,15))
        img[245:296,330:390]=[130,70,45]
        self.assertIsNotNone(recover_server(img,poses,None,15))
        def wrong(frame,model,prev,navy):
            prev[:,0]+=100
            return prev
        detect.side_effect=wrong
        self.assertIsNone(recover_server(img,poses,None,15))
        self.assertIsNone(recover_server(img,[None]*5,None,15))

    def test_broken_exit_requires_two_observations_on_distinct_frames(self):
        route=[(55+j,352+j*7,162-j*2) for j in range(10)]
        points=np.array([[50,288,198,4,4,90],[51,302,187,4,4,100]])
        def find(p):
            return list(interrupted_launches([falling()],[route],p,30))
        result=find(points)
        self.assertEqual([r['frame'] for r in result],[48])
        self.assertEqual(result[0]['source'],'release-gap')
        self.assertFalse(find(points[:1]))
        points[1,0]=50
        self.assertFalse(find(points))
        points[1,:2]=[51,380]
        self.assertFalse(find(points))

    @patch('research.auto_label.target')
    def test_anchor_checks_shirt_without_previous_pose(self,detect):
        image=np.zeros((540,960,3),'uint8')
        def find(frame,model,previous,navy,contact):
            q=person()
            q[:,:2]=q[:,:2]*1.5-[214,124]
            return q
        detect.side_effect=find
        contact=np.array([360,270])
        self.assertIsNone(server_anchor(image,detect,contact))
        image[220:315,330:390]=[125,65,40]
        pose=server_anchor(image,detect,contact)
        np.testing.assert_allclose(pose[11,:2],[360.,240.])

    def test_recovered_pose_needs_review(self):
        row=dict(pose='short serve',pose_score=.93,timing_votes=3,visibility=1.,
                 source='tracknet',release=True,stroke='possible short serve',
                 racket=dict(score=.9,delta_ms=0,head_gap=1.),server_recovered=True)
        guess=propose(row)
        self.assertEqual((guess['shot'],guess['status'],guess['reviewed']),('Serve','review',False))
        self.assertEqual(propose(dict(row,identity_warning='Check hitter'))['shot'],'')


if __name__=='__main__':
    unittest.main()
