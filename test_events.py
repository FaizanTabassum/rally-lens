import unittest
import numpy as np
from events import detect


class Events(unittest.TestCase):
    def setUp(self):
        self.q = np.ones((33,3))
        self.q[:,0] = 100
        self.q[11:13,1] = 60
        self.q[23:25,1] = 100
        self.q[27:29,1] = 160
        self.poses = [self.q.copy() for _ in range(90)]
        self.launch = {i:(120,100-5*(i-40)) for i in range(40,50)}

    def kinds(self, track, contacts=(), label='Lift'):
        return [e.kind for e in detect(self.poses,track,30,contacts,lambda *_:(label,''))]

    def test_serve_without_peak_and_no_double_count(self):
        self.assertEqual(self.kinds(self.launch), ['serve'])
        self.assertEqual(self.kinds(self.launch,[41]), ['serve'])

    def test_pickup_and_lunge(self):
        for q in self.poses[36:45]:
            q[11:13,1] = 90
            q[16,1] = 143
        self.assertEqual(self.kinds({},[40]), ['pickup'])
        incoming = {i:(120,110+5*(i-40)) for i in range(28,40)}
        self.assertEqual(self.kinds({**incoming,**self.launch},[40]), ['hit'])

    def test_pose_alone_is_insufficient(self):
        self.assertEqual(self.kinds({},[40],'Short serve'), ['review'])
        self.poses = [None]*90
        self.assertEqual(self.kinds(self.launch), [])


class ReviewTests(unittest.TestCase):
    def test_nearest_window_only(self):
        from events import Event
        from review import compare
        rows = [dict(match_seconds=t, review='Pickup') for t in (120.1,120.5)]
        result = compare(rows,[Event(12,'hit','Lift')],30,offset=120)
        self.assertEqual([r['status'] for r in result], ['Miss','Conflict'])


class RallyRules(unittest.TestCase):
    def test_merging_prefers_contact_over_peak(self):
        from events import Event, consolidate
        peak = Event(3,'hit','Hit?')
        contact = Event(20,'hit','Lift')
        next_hit = Event(50,'hit','Hit?')
        self.assertEqual(consolidate([peak,contact,next_hit],30),[contact,next_hit])

    def test_missing_pose_and_idle_movement(self):
        from events import rally_events
        self.assertEqual(rally_events([None]*80,{},30,[],None,[35]),[])

    def test_hidden_contact_with_approach_and_departure(self):
        from events import rally_events
        for fps in [24,30,60]:
            q = np.ones((33,3))
            q[:,0] = 100
            q[11:13,1] = 60
            q[23:25,1] = 100
            q[27:29,1] = 160
            poses = [q.copy() for _ in range(2*fps)]
            for j,a in enumerate(poses):
                a[16,:2] = [100+90*(j-fps)/fps,75]
            track = {i:(110,110-100*abs(i-fps)/fps) for i in range(2*fps)
                     if abs(i-fps)>.18*fps}
            result = rally_events(poses,track,fps,[],None,[fps])
            self.assertEqual([e.kind for e in result],['hit'])
            self.assertEqual(rally_events(poses,{},fps,[],None,[fps]),[])

    def test_overlapping_labels_replace_with_count(self):
        from review import count_audit
        from events import Event
        labels = [dict(match_seconds=x,review='Hit') for x in [1,1.7,3]]
        windows = [dict(start_seconds=1,end_seconds=2,near_contacts='1 hit')]
        checks,rows = count_audit(labels,windows,[Event(30,'hit','Lift')],30,0)
        self.assertEqual(checks,[(1,2,1,1)])
        self.assertEqual([r['status'] for r in rows],['Miss'])
        with self.assertRaises(ValueError):
            count_audit(labels,windows*2,[],30,0)

    def test_brief_reach_requires_quiet_play_and_visible_wrist(self):
        from events import brief_pickups, Event
        poses = [None]*90
        for i in (39,40):
            q = np.ones((33,3))
            q[11:13,1],q[23:25,1],q[27:29,1] = 85,100,150
            q[15,1] = 120
            poses[i] = q
        def check(track, known=()):
            return list(brief_pickups(poses,track,30,[40,46],known))
        self.assertEqual([e.frame for e in check({})],[40])
        self.assertEqual(check({},[Event(41,'pickup','Pickup?')]),[])
        self.assertEqual(check({i:(i*4,180) for i in range(25,48)}),[])
        for i in (39,40):
            poses[i][15,2]=.3
        self.assertEqual(check({}),[])


class StrokeEstimates(unittest.TestCase):
    def test_missing_pose(self):
        from predict import describe_hit
        self.assertEqual(describe_hit([None]*60,{},30,30),('Unknown','Unknown'))

    def test_hand_and_stroke_are_independent(self):
        from unittest.mock import patch
        import predict
        with patch.object(predict,'pose_windows',return_value=[np.zeros(2)]*3), \
             patch.object(predict,'classify') as model:
            model.side_effect = [['short serve']*3,['backhand']*3]
            self.assertEqual(predict.describe_hit([None]*60,{},30,30),('Unknown','Backhand'))
            model.side_effect = [['smash']*3,['unmarked']*3]
            self.assertEqual(predict.describe_hit([None]*60,{},30,30),('Smash','Unknown'))

    def test_elevated_arm_needs_multiple_visible_frames(self):
        from predict import overhead_motion
        q = np.ones((33,3))
        q[11,1],q[23,1],q[13,1],q[15,1] = 60,100,50,30
        self.assertFalse(overhead_motion([None,q,None],1,30))
        self.assertTrue(overhead_motion([q]*15,7,30))
        q[15,2]=.1
        self.assertFalse(overhead_motion([q]*15,7,30))

    def test_extended_vote_requires_four_and_rejects_serve(self):
        from unittest.mock import patch
        import predict
        with patch.object(predict,'pose_windows',return_value=[np.ones(2)]*3), \
             patch.object(predict,'classify') as model:
            model.side_effect = [['lift']*4+['drive']*3,['short serve']*7,
                                 ['push']*3+['lift']*2+['drive']*2]
            for result in ['Lift','Unknown','Unknown']:
                self.assertEqual(predict.extended_vote([],30,30),result)


class OverheadTests(unittest.TestCase):
    def test_flight_conflict_and_split_vote(self):
        from unittest.mock import patch
        import predict
        with patch.object(predict,'overhead_evidence',return_value=(10,.8,50,'down')), \
             patch.object(predict,'pose_windows',return_value=[np.zeros(2)]*3), \
             patch.object(predict,'overhead_votes') as model:
            model.side_effect = [['clear']*3,['smash','drop','smash'],['drop']*3]
            for label in ['Overhead','Possible Smash','Drop']:
                self.assertEqual(predict.overhead_prediction([],{},10,30)[0],label)

    def test_wrist_extension_and_missing_flight(self):
        import predict
        poses = [np.ones((33,3)) for _ in range(40)]
        for i,q in enumerate(poses):
            q[11,1],q[13,1],q[15,1],q[23,1] = 60,55,25+abs(20-i),110
        evidence = predict.overhead_evidence(poses,{},12,30)
        self.assertEqual(evidence[0],20)
        self.assertEqual(evidence[3],'unknown')
        self.assertEqual(predict.overhead_prediction(poses,{},12,30)[0],'Overhead')


class MotionFeatures(unittest.TestCase):
    def test_static_and_straight_arm(self):
        from motion import augment
        x = np.zeros((1,552),dtype=np.float32)
        joints = x[:,:288].reshape(1,12,2,12)
        joints[:,2,0,:] = .2
        joints[:,4,0,:] = .4
        y = augment(x)
        self.assertTrue(np.isfinite(y).all())
        np.testing.assert_allclose(y[0,624:648:2],1)
        np.testing.assert_allclose(y[0,-4:],0)
        joints[:,4,0,6:] += .2
        self.assertGreater(augment(x)[0,-4],0)

    def test_exported_blend(self):
        from predict import overhead_votes
        labels = overhead_votes(np.zeros((2,552),dtype=np.float32))
        self.assertEqual(len(labels),2)
        self.assertTrue(set(labels)<= {'clear','drop','smash'})
