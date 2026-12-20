"""File transfer, motion evidence and independent video classifier checks."""
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from research import video_review as vr
from research.distilled import temporal_pool


class VideoReviewTest(unittest.TestCase):
    def setUp(self):
        self.event = dict(time=1., anchor=[.5, .5, .06], overhead=False,
                          estimate='unsure', pose=None)
        self.request = dict(format='rallylens-request-1', match=10, bytes=100,
                            duration=2., events=[self.event])
        self.movie = Mock()
        self.movie.stat.return_value.st_size = 100

    def test_request(self):
        with patch.object(vr.cv2, 'VideoCapture') as factory:
            cap = factory.return_value
            cap.get.side_effect = lambda key: 60 if key == vr.cv2.CAP_PROP_FRAME_COUNT else 30
            self.assertEqual(vr.request_rows(self.request, self.movie), [self.event])
            cap.release.assert_called_once()
            for change in [dict(bytes=101), dict(duration=5), dict(duration=float('nan')),
                           dict(events=[]), dict(events=[self.event, self.event]),
                           dict(events=[None]), dict(format='other')]:
                with self.assertRaises(ValueError):
                    vr.request_rows({**self.request, **change}, self.movie)
            for change in [dict(anchor=[1, 2]), dict(time=-1), dict(serveMotion='false'),
                           dict(anchor=[.5, .5, 0]), dict(anchor=[.5, float('nan'), .1])]:
                with self.assertRaises(ValueError):
                    vr.request_rows(dict(self.request, events=[{**self.event, **change}]), self.movie)

    def test_encoder_and_shot_head(self):
        x = np.random.default_rng(23).normal(size=(6, 8, 1024))
        np.testing.assert_allclose(vr.changes(x), vr.changes(x+4), atol=1e-7)
        head = vr.fit_head(x, ['clear', 'drive', 'serve']*2, vr.BASE)
        self.assertEqual(set(vr.video_scores(head, vr.BASE, x[0])), {'clear', 'drive', 'serve'})
        with self.assertRaises(ValueError):
            vr.video_scores(head, vr.STUDENT, x[0])
        tokens = torch.arange(8.).repeat_interleave(576).view(1, -1, 1).expand(-1, -1, 1024)
        np.testing.assert_array_equal(temporal_pool(tokens)[:, 0], np.arange(8))
        with self.assertRaises(ValueError):
            temporal_pool(tokens[:, 1:])

    def test_contact_requires_local_evidence_and_departure(self):
        points = [[8, 320, 180, .9], [9, 335, 175, .9], [10, 350, 170, .9]]
        def contact(flight, x=320):
            return vr.contact(self.event['anchor'], dict(shuttle=flight, racket=[[8, x, 180, 6]]))
        self.assertTrue(contact(points)['racket'])
        self.assertIsNone(contact(points, 500))
        self.assertIsNone(contact(points[:2]))
        self.assertIsNone(contact(points[:2]+[[10, 320, 180, .9]]))
        self.assertIsNone(contact([[i, x+180, y, p] for i, x, y, p in points], 500))

    def test_suggestions_require_support(self):
        scores = dict(serve=1., lift=.5, smash=.2)
        cue = dict(height=-.8, slope=-.7, turn=True, racket=False)
        with patch.object(vr, 'contact', return_value=cue):
            self.assertIsNone(vr.review(self.event, {}, scores)['suggestion'])
            row = dict(self.event, serveMotion=True)
            self.assertEqual(vr.review(row, {}, scores)['suggestion'], 'serve')
            self.assertIsNone(vr.review(row, {}, dict(scores, lift=.95))['suggestion'])
        empty = dict(shuttle=[], racket=[])
        scores['smash'] = 2.
        self.assertIsNone(vr.review(self.event, empty, scores)['suggestion'])
        self.assertEqual(vr.review(dict(self.event, overhead=True), empty, scores)['suggestion'], 'smash')

    def test_edge_events_keep_their_indices(self):
        self.event['time'] = .1
        with patch.object(vr, 'request_rows', return_value=[self.event]):
            encoder = Mock()
            encoder.name = vr.BASE
            result = vr.analyse(self.request, self.movie, encoder, {'encoder': vr.BASE}, None, None)
            encoder.assert_not_called()
        self.assertEqual(result['match'], self.request['match'])
        self.assertEqual(result['events'][0]['time'], .1)
        self.assertIsNone(result['events'][0]['suggestion'])
