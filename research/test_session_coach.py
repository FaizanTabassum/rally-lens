import unittest

import numpy as np

from research.session_coach import assess, measure, portrait, position, summary


def movement():
    t = np.arange(301) / 30
    # One torso width out, then back across halfway at 5.5s.
    x = np.interp(t, [4.6, 4.95, 5.1, 5.9], [0, 40, 40, 0])
    return np.column_stack((t, x, np.full_like(t, 40), np.full_like(t, 60)))


def contact(t, shot='Lift', segment=1):
    return dict(time_s=t, shot=shot, segment=segment, zone=None)


class TestSessionCoach(unittest.TestCase):
    def test_mirror_and_scale(self):
        for factor in [1, -2]:
            p = movement()
            p[:, 1] = p[:, 1] * factor + 100
            p[:, 2:] *= abs(factor)
            m = measure(p, 5, 0, 10)
            self.assertEqual(m['half_return_s'], .5)
            self.assertEqual(m['foot_span'], 1.5)
            self.assertEqual(m['travel'], 1)

    def test_one_foot_does_not_imply_a_narrow_stance(self):
        p = movement()
        p[:, 3] = np.nan
        p[150, 3] = 4
        self.assertIsNone(measure(p, 5, 0, 10)['foot_span'])

    def test_no_crossing_from_one_outlier(self):
        p = movement()
        p[150:, 1] = 40
        p[162, 1] = 18
        m = measure(p, 5, 0, 10)
        self.assertIsNone(m['half_return_s'])
        self.assertEqual(m['status'], 'no crossing in window')

    def test_gap_and_jump_stop_observation(self):
        p = movement()
        missing = np.delete(p, np.arange(155, 163), axis=0)
        jumped = p.copy()
        jumped[158:, 1] += 150
        for samples in [missing, jumped]:
            m = measure(samples, 5, 0, 10)
            self.assertIsNone(m['half_return_s'])
            self.assertEqual(m['status'], 'short window')

    def test_clipped_setup_and_small_shift(self):
        p = movement()
        self.assertEqual(measure(p, 5, 4.65, 6)['status'], 'insufficient track')
        p[:, 1] *= .1
        self.assertEqual(measure(p, 5, 0, 10)['status'], 'small shift')

    def test_cut_or_next_contact_limits_recovery(self):
        rows = [contact(5, 'Smash'), contact(5.8, 'Drive', 2)]
        assess(rows, movement(), [0, 5.4, 10])
        self.assertIsNone(rows[0]['half_return_s'])
        self.assertIsNone(rows[0]['next_shot'])
        rows = [contact(5, 'Smash'), contact(5.55, 'Drive')]
        assess(rows, movement(), [0, 10])
        self.assertEqual(rows[0]['interval_s'], .55)
        self.assertIsNone(rows[0]['half_return_s'])

    def test_new_serve_and_duplicate(self):
        rows = [contact(5), contact(6.5, 'short serve')]
        assess(rows, movement(), [0, 10])
        self.assertIsNone(rows[0]['interval_s'])
        with self.assertRaises(ValueError):
            assess([contact(5), contact(5.01)], movement(), [0, 10])

    def test_depth_requires_consistent_visible_shoes(self):
        matrix = np.diag([.01, .01, 1.])
        feet = np.tile([400., 330., 25.], (4, 1))
        self.assertEqual(position(feet, matrix), 'mid')
        feet[:, 1] = 468
        self.assertIsNone(position(feet, matrix))
        feet[:, 1] = 330
        feet[:, 2] = 0
        self.assertIsNone(position(feet, matrix))
        self.assertIsNone(position(np.empty((0, 3)), matrix))

    def test_footwork_comparison_needs_five_visible_lifts(self):
        rows = [contact(t) for t in [1, 2, 3, 4, 5, 6]]
        assess(rows, movement(), [0, 10])
        for r, span in zip(rows, [1.5, 3., None, 2., 1., 1.]):
            r['foot_span'] = span
        self.assertEqual(summary(rows)['drills'][-1]['times'], [2, 4])
        self.assertEqual(len(summary(rows[:-1])['drills']), 1)

    def test_reviews_unowned_and_isolated_do_not_enter_profile(self):
        def shot(frame, player, side, review=False):
            return dict(frame=frame, shot='lift', player=player, side=side, review=review)
        events = [shot(5, 'N1', 'near'), shot(30, 'F1', 'far'),
                  shot(54, None, 'near'), shot(141, 'N2', 'near', True),
                  shot(158, 'F2', 'far')]
        result = portrait(events, {}, 200)
        self.assertEqual(result['skipped'], {'unassigned': 1, 'review': 1, 'isolated': 1})
        self.assertEqual(set(result['players']), {'N1', 'F1'})
        for v in result['players'].values():
            self.assertEqual(v['count'], 1)
            self.assertEqual(v['movement'], {'insufficient track': 1})
            self.assertEqual(v['depth_by_shot'], {})
            self.assertEqual(v['drills'], [])

