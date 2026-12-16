import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from research.flight import classify_turn, spots, trajectories, turns
from research.flight_review import proposals, report
from research.verify_windows import shirt_coverage


class FlightTest(unittest.TestCase):
    def test_faint_blur(self):
        b = np.zeros((360,640,3), dtype='uint8')
        b[10:14,10:22] = (165,210,210)
        self.assertEqual(len(list(spots(b))), 1)
        b[10:14,10:22] = (210,210,210)
        self.assertFalse(list(spots(b)))

    def test_ignore_post_and_bridge_dropout(self):
        points = []
        for i in range(45):
            points.append([i,200,80,3,7,180])
            if i not in (8,9):
                points.append([i,30+i*3,50+i,4,3,110])
        lines = list(trajectories(np.array(points), 60))
        self.assertEqual(len(lines), 1)
        self.assertEqual(len(lines[0]), 43)
        self.assertFalse(list(trajectories(np.empty((0,6)),60)))

    def test_turn_rejects_straight_flight_and_teleport(self):
        incoming = [(i,200-4*i,20+5*i) for i in range(12)]
        straight = [(i,200-4*i,20+5*i) for i in range(12,24)]
        exit_arc = [(i,156+12*(i-11),75+6*(i-11)) for i in range(12,24)]
        self.assertEqual(turns([incoming,straight],60), [])
        self.assertEqual(turns([incoming,[(i,x+250,y) for i,x,y in exit_arc]],60), [])
        self.assertEqual(turns([incoming,exit_arc],60)[0]['frame'],11)

    def test_identity_when_arm_covers_shirt(self):
        torso = np.array([[80,50],[120,50],[80,100],[120,100]])
        mask = np.zeros((150,200), dtype='uint8')
        mask[50:100,80:120] = 1
        mask[65:85] = 0
        self.assertGreater(shirt_coverage(mask,torso,(200,150)),.33)
        self.assertEqual(shirt_coverage(mask,torso+60,(200,150)),0)

    def test_pose_and_flight_must_agree(self):
        poses = np.zeros((25,33,3))
        poses[:,:,2] = 1
        poses[:,11:13,1] = 120
        poses[:,23:25,1] = 165
        poses[:,15:17,1] = 90
        e = dict(x=0,y=60,dy=70,slope=.55,pixels_per_second=900)
        model = dict(labels=['smash','clear','drop'])
        with patch('predict.logits',return_value=np.log([[.3,.65,.05]])):
            def infer():
                return classify_turn(e,poses,12,15,model)
            self.assertEqual(infer()['stroke'],'possible smash')
            e.update(dy=-60,slope=-.4)
            self.assertEqual(infer()['stroke'],'possible clear')
            e.update(x=200)
            self.assertIsNone(infer())
            e.update(x=0)
            poses[:,15:17,2]=0
            self.assertIsNone(infer())

    def test_wrong_cache_and_safe_report(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            path = d/'A & <B>.mp4'
            path.touch()
            np.savez(d/'points.npz',source='old')
            with self.assertRaises(ValueError):
                proposals(d/'points.npz',path)
            (d/'summary.json').write_text(json.dumps(dict(navy=True,frames=45,fps=30,suggestions={})))
            (d/'events.json').write_text('[]')
            report(path,d)
            page = (d/'review.html').read_text()
            self.assertNotIn('<B>',page)
            self.assertIn('A%20%26%20%3CB%3E.mp4',page)


class TimingTest(unittest.TestCase):
    def test_rejects_truncated_timestamp_cache(self):
        from research.flight import identity
        with TemporaryDirectory() as folder:
            video = Path(folder)/'video.mp4'
            video.touch()
            cache = Path(folder)/'points.npz'
            np.savez(cache, source=identity(video), times=[0.0], fps=25,
                     points=np.empty((0, 6)), decoded_frames=2)
            with self.assertRaisesRegex(ValueError, 'Incomplete timestamp'):
                proposals(cache, video)

    @patch('research.flight_scan.subprocess.check_output', return_value='552\n')
    def test_trimmed_movie_uses_decoded_frame_count(self, probe):
        from research.flight_scan import check_frame_count
        video = Path('trimmed.mp4')
        check_frame_count(video, 552, 552, 'ffmpeg')
        probe.assert_not_called()
        check_frame_count(video, 552, 700, '/opt/bin/ffmpeg')
        self.assertEqual(probe.call_args.args[0][0], '/opt/bin/ffprobe')
        with self.assertRaises(ValueError):
            check_frame_count(video, 551, 700, 'ffmpeg')
        with self.assertRaises(ValueError):
            check_frame_count(video, 0, 0, 'ffmpeg')

    def test_seek_drift(self):
        from research.flight_review import sample_frames
        # Simulate a capture that seeks three frames late.
        class Video:
            def set(self, key, t):
                self.frame=round(t*60/1000)+2
            def grab(self):
                self.frame+=1
                return True
            def get(self, key):
                return self.frame*1000/60
            def retrieve(self):
                return True,self.frame
        self.assertEqual(sample_frames(Video(),2.,60,4,2),[112,116,120,124,128])

    def test_rising_arc_needs_release_and_no_duplicate(self):
        from research.service import release_events
        points = np.array([[t,100,190+3*t,4,4,100] for t in range(8)])
        line = [(t,118+4*(t-10),190-8*(t-10)) for t in range(10,20)]
        found = list(release_events(points,[line],[],60))
        self.assertEqual([r['frame'] for r in found],[7])
        self.assertFalse(list(release_events(points,[line],found,60)))
        self.assertFalse(list(release_events(points[:2],[line],[],60)))
