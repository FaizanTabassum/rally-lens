"""Synthetic gates for overlaps, first impact and uncertain rally outcomes."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from research.landing import court_call, descent, estimate, outcome
from research.overlap_flow import agree, recover, red_fix
from research.rally_finish import verify


class OverlapTests(TestCase):
    def setUp(self):
        self.matrix = np.diag([.01, .01, 1.])
        self.foot = np.array([215., 300.])

    def test_two_independent_directions(self):
        f = self.foot
        self.assertIsNone(agree(None, f, 'far', self.matrix, []))
        self.assertIsNone(agree(f, f+45, 'far', self.matrix, []))
        self.assertIsNone(agree(f, f, 'near', self.matrix, []))
        self.assertIsNone(agree(f, f, 'far', self.matrix, [dict(foot=f, xy=f*.01)]))
        self.assertEqual(agree(f, f+4, 'far', self.matrix, [])['foot'], [217., 302.])

    @patch('research.overlap_flow.follow')
    def test_no_cross_cut_or_one_sided_recovery(self, flow):
        anchor = dict(far1=dict(foot=self.foot, xy=self.foot*.01))
        images = [None]*11
        args = ([anchor, {}, anchor],images,[0,5,10],self.matrix)
        self.assertFalse(any(recover(*args,[7])))
        self.assertFalse(any(recover([anchor,{},{}],images,[0,5,10],self.matrix,[])))
        flow.assert_not_called()
        flow.return_value = {5:self.foot}
        added = recover(*args,[])
        self.assertEqual(added[1]['far1']['method'], 'two-way flow')
        self.assertFalse(args[0][1])
        self.assertFalse(added[0])

    def test_short_blank_images_do_not_invent_motion(self):
        frame = np.zeros((540,960),'uint8')
        anchor = dict(far1=dict(foot=self.foot, xy=self.foot*.01))
        self.assertFalse(any(recover([anchor,{},anchor],[frame]*11,[0,5,10],self.matrix,[])))

    @patch('research.overlap_flow.feet', return_value=(210, 295, 29, 42))
    def test_red_shoes_require_separation(self, _):
        pos = dict(far1=dict(foot=self.foot, xy=self.foot*.01, pose_supported=True))
        args = ([pos], [None]*5, [2], self.matrix)
        self.assertFalse(red_fix(*args))
        pos['far1'].update(foot=[210,322],xy=[2.1,4.3])
        self.assertEqual(red_fix(*args)[0][1],'conflict')
        self.assertFalse(red_fix(*args,cuts=[3]))
        pos['far2'] = {}
        self.assertFalse(red_fix(*args))

    def test_clock_and_predictions_must_match(self):
        shot = dict(shot='Drive', time_s=1.2)
        r = dict(id='example', start=1, end=2, events=[shot])
        source = dict(r,sequence=[shot])
        verify(r,source,6)
        for change in [dict(end=3),dict(sequence=[dict(shot,side='near')]),dict(sequence=[])]:
            with self.assertRaises(ValueError):
                verify(r,dict(source,**change),6)


class LandingTests(TestCase):
    def setUp(self):
        self.event = dict(time_s=.08, shot='Drive',side='near')
        self.r = dict(start=0.,end=.6,events=[self.event])
        y = np.r_[np.arange(220,350,10), 340,333,330,333,339,344, np.full(23,346)]
        self.path = np.column_stack((np.arange(len(y))/30, np.full(len(y),305), y))
        self.matrix = np.diag([.01,.01,1.])
        self.dots = np.array([[12,305,340,6,4,17,36,90,220]],float)

    def find(self, path=None, cuts=(), dots=None):
        return estimate(self.r,self.path if path is None else path,self.matrix,
                        self.dots if dots is None else dots,cuts)

    def test_first_bounce_precedes_roll(self):
        item = self.find()
        self.assertEqual(item['time_s'],.4)
        self.assertEqual(item['bounds'],'inside')
        self.assertEqual(item['court_m'],[3.05,3.4])
        self.assertEqual(item['rest_px'],[305.,346.])
        self.assertEqual(outcome(item,self.event,self.path)[0],'near')

    def test_reject_cut_missing_pixels_and_static_objects(self):
        self.assertIsNone(self.find(cuts=[16]))
        self.assertIsNone(self.find(dots=np.empty((0,9))))
        stationary = self.path.copy()
        stationary[:,2] = 338
        self.assertIsNone(self.find(stationary))

    def test_skip_broken_descent(self):
        self.assertFalse(descent(self.path,2))
        self.assertFalse(descent(np.delete(self.path,[8,9,10],axis=0),9))
        self.assertIsNone(self.find(path=self.path[:14]))

    def test_bounce_without_settlement_cannot_award_point(self):
        item = self.find(path=self.path[:20])
        self.assertEqual(item['support'],'review')
        self.assertIsNone(item['court_m'])
        self.assertIsNone(outcome(item,self.event,self.path)[0])

    def test_no_call_for_boundary_or_net(self):
        for point,expected in [([46,340],'line review'),([305,665],'net review'),
                               ([-160,330],'outside'), ([305,920],'inside')]:
            self.assertEqual(court_call(np.array(point),self.matrix)[0],expected)
        for bounds in ['net review','line review','unknown']:
            self.assertIsNone(outcome(dict(self.find(),bounds=bounds),self.event,self.path)[0])

    def test_no_points_from_serves_stale_hits_and_gaps(self):
        item = self.find()
        self.assertIsNone(outcome(item,dict(self.event,shot='short_serve'),self.path)[0])
        self.assertIsNone(outcome(item,dict(self.event,time_s=-3),self.path)[0])
        self.assertIsNone(outcome(item,self.event,self.path[7:])[0])
        self.assertIsNone(outcome(item,self.event,self.path[:10])[0])
        self.assertIsNone(outcome(None,self.event,self.path)[0])

    def test_out_requires_direct_unreturned_flight(self):
        item = dict(self.find(),bounds='outside')
        self.assertIsNone(outcome(item,self.event,self.path)[0])
        self.path[:,1] = np.arange(len(self.path))*16
        self.assertEqual(outcome(item,self.event,self.path)[0],'far')
        self.assertIsNone(outcome(item,dict(self.event,side='far'),self.path)[0])
        self.path[5:9,1] -= 65
        self.assertIsNone(outcome(item,self.event,self.path)[0])

