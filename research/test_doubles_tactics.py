"""Small synthetic coverage tests for the doubles review."""
import unittest

import numpy as np

from research.doubles_check import contact_checks, spot_checks
from research.doubles_tactics import (analyze, at_contact, changes, choice, clock, formation,
                                      pair, shared_reach, summarize)
from research.doubles_tracks import assign, detections, shoe_pairs, stabilize
from research.doubles_view import intensity, paired_points


def player(x, y):
    return dict(xy=np.array([x, y], float), foot=np.array([x, y], float), pose=None)


class DoublesTests(unittest.TestCase):
    def test_shape(self):
        self.assertEqual(formation([[2, 3], [5, 2]]), 'side by side')
        self.assertEqual(formation([[2, 3], [2, 5]]), 'front and back')
        self.assertEqual(formation([[2, 3], [4, 5]]), 'staggered')
        self.assertEqual(formation([[2, 3], [2.5, 3]]), 'close')
        self.assertIsNone(formation([[2, 3], [2, np.nan]]))
        self.assertIsNone(formation([[2, 3]]))

    def test_front_is_relative_to_net(self):
        frame = dict(far1=player(1, 1), far2=player(1, 5),
                     near1=player(3, 8), near2=player(3, 12))
        self.assertEqual(pair(frame, 'far')['front'], 2)
        self.assertEqual(pair(frame, 'near')['front'], 1)
        self.assertEqual(pair(frame, 'far')['lane'], 'right')
        self.assertIsNone(pair({}, 'far'))

    def test_transition_and_swap_require_three_each(self):
        side = dict(shape='side by side', front=None)
        front = dict(shape='front and back', front=1)
        swap = dict(front, front=2)
        self.assertFalse(changes([side]*3+[front]*2))
        self.assertFalse(changes([side]*3+[None]+[front]*4))
        out = changes([side]*3+[front]*3+[swap]*3)
        self.assertEqual([d['frame'] for d in out], [3, 6])
        self.assertEqual([d['front_swap'] for d in out], [False, True])

    def test_contact_consensus(self):
        state = dict(shape='side by side', front=None, lane='middle')
        self.assertIsNone(at_contact([state, None, state], 1))
        self.assertIsNone(at_contact([state, None, state], 0)['shape'])
        self.assertIsNone(at_contact([state, dict(state, lane='left')], 0)['lane'])
        self.assertEqual(at_contact([state, state], 1), state)

    def test_unsupported_or_serve_no_practice_option(self):
        team = dict(shape='side by side', lane='right')
        for shot in ('Serve', 'short_serve', 'Hit', 'Unknown'):
            self.assertIsNone(choice(shot, team, False))
        self.assertIsNone(choice('Smash', None, False))
        self.assertIsNone(choice('Drop', dict(team, shape=None), False))
        self.assertIn('right', choice('Lift', team, False))

    def test_shared_reach_requires_two_wrist_observations(self):
        def arm(x, wrist):
            pose = np.zeros((33, 3))
            pose[16] = [wrist, 100, 1]
            return dict(center=np.array([x, 100]), scale=33, pose=pose)
        point = np.array([100, 100])
        f = dict(far1=arm(53, 89), far2=arm(148, 113))
        self.assertTrue(shared_reach([f], 0, point))
        self.assertFalse(shared_reach([f], 0, None))
        self.assertFalse(shared_reach([f], 1, point))
        f['far2'] = arm(148, 146)
        self.assertFalse(shared_reach([f], 0, point))
        f['far2'] = arm(148, 113)
        f['far2']['pose'][16, 2] = .1
        self.assertFalse(shared_reach([f], 0, point))

    def test_no_extrapolation(self):
        r = dict(id='clip', start=10, end=10.3, sequence=[
            dict(shot='Lift', time_s=t) for t in (9.99, 10.02, 10.29)])
        f = dict(near1=player(1, 9), near2=player(1, 12))
        result = analyze(r, [f, f], 'personal', {})
        self.assertEqual([e['frame'] for e in result['events']], [None, 0, None])
        self.assertEqual([bool(e['cue']) for e in result['events']], [False, True, False])
        self.assertEqual(summarize([result])['all_four'], 0)
        self.assertEqual(clock(119.999), '02:00.00')

    def test_duplicate_crops_and_low_foot_visibility(self):
        pose = np.ones((33, 3))
        pose[:, 0] = 520
        pose[11:13, 1] = 175
        pose[23:25, 1] = 205
        pose[27:, 1] = 252
        row = np.r_[np.zeros(5), pose.ravel()]
        mat = np.diag([.01, .01, 1.])
        self.assertEqual(len(detections([row, row], mat, 'personal')), 1)
        row[-1::-3][:6] = .2
        self.assertFalse(detections([row], mat, 'personal'))

    def test_ambiguous_red_player_is_omitted(self):
        ref = np.array([520., 240., 14., 0., 520., 190., 32.])
        p = dict(side='far', foot=ref[:2], center=ref[4:6])
        self.assertFalse(assign([p, dict(p)], ref, {}, 'personal', 0, np.eye(3), {}))
        self.assertFalse(assign([p], None, {}, 'personal', 0, np.eye(3), {}))

    def test_socks_require_evidence_against_static_court(self):
        frame = np.full((540, 960, 3), [130, 200, 100], dtype=np.uint8)
        mat = np.diag([.01, .01, 1.])
        bg = frame[180:390, :500].copy()
        for i in (160, 204):
            frame[312:321, i-4:i+4] = [72, 106, 132]
            frame[321:327, i-4:i+4] = [131, 161, 145]
            frame[327:334, i-6:i+6] = [83, 90, 84]
        self.assertIn('far2', shoe_pairs(frame, mat, bg))
        self.assertFalse(shoe_pairs(frame, mat, frame[180:390, :500]))

    def test_gaps_and_jumps_are_missing(self):
        f = dict(far1=player(2, 2))
        seq = stabilize([f, f, {}, f, dict(far1=player(5, 5))])
        self.assertEqual([bool(v) for v in seq], [True, True, False, False, False])

    def test_maps_use_paired_samples_and_reflect_near_depth(self):
        f = dict(near1=player(1, 10.4), near2=player(3, 8.4))
        data = dict(rallies=[dict(positions=[f, dict(near1=player(3, 9))],
                                  formations=dict(near=[pair(f, 'near'), None]))])
        pts = list(paired_points(data, 'near', [1]))
        np.testing.assert_allclose(pts, [[1, 3]])
        self.assertEqual(np.unravel_index(intensity(pts).argmax(), (135, 123)), (60, 20))
        self.assertFalse(intensity([]).any())

    def test_reference_checks_do_not_reuse_an_event(self):
        marks = [dict(side='near', seconds='1.0')]*2
        event = dict(time_s=1., side='near')
        r = dict(id='test', start=1., events=[event], positions=[dict(near1=player(70, 80))],
                 formations=dict(near=[None]))
        data = dict(profile='personal', hz=6, rallies=[r])
        stats = contact_checks(data, marks)
        self.assertEqual(stats['time_side_matches'], 1)
        self.assertEqual(stats['near']['pair_observed'], 0)
        checks = {'test': [0, [1, 1], [1, 1], [70, 80], [70, 81]]}
        self.assertEqual(spot_checks(data, checks)['within_20px'], 1)


if __name__ == '__main__':
    unittest.main()
