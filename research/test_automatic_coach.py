"""Recording-free checks for the automatic and abstaining coaching paths."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from research.automatic_coach import assign, combine, decision, export, possible_winner
from research.biomechanics import OFFSETS, angle, mechanics, narrowing, shoulder_turn, wrist_support
from research.coach_benchmark import blocks, score


def event():
    return dict(t=2., frame=60, clip='test', shot='Lift', observed=True, score=.84,
                overlap=False, out_of_reach=False,
                flight=dict(launch=False, shoe_support=.95, duration=.4, speed=300,
                            arrival=110, impulse=350, height=-.5, y=180, vx=-40,
                            apex=110, rise=70))


def poses():
    xyz = np.zeros((len(OFFSETS), 33, 3))
    for i, side in enumerate((-1, 1)):
        for j, point in ((11, [.2*side, 0, 0]), (23, [.15*side, .5, 0]),
                         (25, [.2*side, .9, 0]), (27, [.2*side, .9, .35]),
                         (13, [.4*side, 0, 0]), (15, [.4*side, .22, 0])):
            xyz[:, j+i] = point
    p = np.ones_like(xyz)
    p[:, :, :2] = xyz[:, :, :2]*50 + [100, 100]
    return p, xyz


class AutomaticTests(unittest.TestCase):
    def test_contact_quality(self):
        e = event()
        rally = {'likely': True}
        self.assertIsNone(decision(e, rally))
        for field, v in [('observed', False), ('score', float('nan')), ('shot', 'Uncertain'),
                         ('overlap', True), ('out_of_reach', True), ('shot', 'Smash')]:
            self.assertIsNotNone(decision(dict(e, **{field: v}), rally, True))
        self.assertIsNotNone(decision(e, None))
        self.assertIsNotNone(decision(e, {'likely': False}))

    def test_weak_contact_needs_incoming_flight_and_wrist(self):
        e = dict(event(), score=.53)
        r = {'likely': True}
        self.assertIsNotNone(decision(e, r))
        self.assertIsNone(decision(e, r, True))
        e['flight']['arrival'] = 0
        self.assertIsNotNone(decision(e, r, True))
        p, _ = poses()
        self.assertTrue(wrist_support(p, p[9, 16, :2], 'right'))
        p[:, 16, 2] = .1
        self.assertFalse(wrist_support(p, p[9, 16, :2], 'right'))

    def test_uniqueness_and_cut(self):
        r = dict(id=1, first=64, last=75, likely=True)
        groups, skipped = assign([event()], [r], 30, [62])
        self.assertEqual(groups[1], [])
        self.assertEqual(len(skipped), 1)
        groups, skipped = assign([event()], [r, dict(r, id=2, first=60)], 30, [])
        self.assertEqual(len(groups[2]), 1)
        self.assertEqual(groups[1], [])

    def test_finish_requires_fall_and_observed_stop(self):
        p = np.full((120, 2), np.nan)
        p[74:81] = np.column_stack([np.full(7, 200), np.linspace(272, 300, 7)])
        p[81:94] = [201, 300]
        r = dict(last=80, turns=[60])
        def check(cuts=()):
            return possible_winner(event(), r, p, 30, cuts, np.diag([.01, .02, 1.]))
        self.assertTrue(check())
        self.assertFalse(check([87]))
        r['turns'].append(75)
        self.assertFalse(check())
        r['turns'].pop()
        p[81:] = np.nan
        self.assertFalse(check())

    def test_pose_visibility_is_per_metric(self):
        p, w = poses()
        d = mechanics(p, w, np.array([100, 75]), 'right', False)
        self.assertEqual(d['right_knee_bend_deg'], 90)
        self.assertEqual(d['elbow_deg'], 90)
        self.assertEqual(d['contact_above_shoulder'], 1)
        self.assertEqual(d['hip_offset'], 0)
        p[:, 16, 2] = 0
        d = mechanics(p, w, np.full(2, np.nan), 'right', True)
        self.assertIsNone(d['elbow_deg'])
        self.assertIsNone(d['contact_above_shoulder'])
        self.assertIsNone(d['hip_offset'])
        self.assertEqual(mechanics(p, w, np.full(2, np.nan), 'left', False)['elbow_deg'], 90)
        self.assertTrue(np.isnan(angle(*np.zeros((3, 3)))))

    def test_shoulder_angle_wrap_and_missing_frames(self):
        _, w = poses()
        theta = np.radians(np.linspace(170, 200, len(w)))
        w[:, 12] = w[:, 11] + .4*np.column_stack([np.cos(theta), np.zeros(len(w)), np.sin(theta)])
        visible = np.ones(len(w), bool)
        # Median of the first five angles is 174, the last five 196.
        self.assertAlmostEqual(shoulder_turn(w, visible), 22)
        visible[4:10] = False
        self.assertIsNone(shoulder_turn(w, visible))

    def test_narrowing_requires_pairs_throughout(self):
        t = np.arange(61)/30
        p = np.column_stack((t, t, np.ones_like(t), np.where(t < 1.4, 2., 1.)))
        self.assertEqual(narrowing(p, 1., 2.), .4)
        self.assertIsNone(narrowing(p, 1., 1.45))
        p[34:40, 3] = np.nan
        self.assertIsNone(narrowing(p, 1., 2.))

    def test_splits_must_be_disjoint_and_complete(self):
        spans = {'a': [0, 2], 'b': [2, 3]}
        self.assertEqual(blocks(spans, [[0, 2], [2, 4]]), [['a'], ['b']])
        for intervals in [[[0, 2.1], [2, 4]], [[0, 1], [2, 3]]]:
            with self.assertRaises(ValueError):
                blocks(spans, intervals)

    def test_no_contacts_and_one_to_one_denominators(self):
        with tempfile.TemporaryDirectory() as out:
            report = combine([dict(contacts=[], review=[], rallies=[])])
            export(report, Path(out))
            self.assertTrue((Path(out)/'Session.md').is_file())
            self.assertEqual(report['count'], 0)
        counts = score({'test': {'marks': [[2, 'Lift'], [3, 'Clear']]}}, {'test': [event(), event()]})
        self.assertEqual(counts['correct'], 1)
        self.assertEqual(counts['missed'], 1)
        self.assertEqual(counts['false_positives'], 1)

