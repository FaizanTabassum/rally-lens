import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from research.tutorial_fit import prepare, target_label
from shuttle import track_frames


class TutorialTest(unittest.TestCase):
    def test_serve_labels(self):
        for subtype,label in [('High / long','long serve'),('Low / short','short serve'),
                              ('Drive',None),('Flick',None)]:
            self.assertEqual(target_label(dict(shot='Serve',variation=subtype)),label)

    def test_gates_and_window_order(self):
        with TemporaryDirectory() as d:
            folder=Path(d)
            row=dict(shot='Drop',demonstration='Standard drop',status='observed',
                     full_player=True,clip_frame=12,clip='01.mp4')
            items=[row,dict(row,clip='02.mp4',status='swing estimate'),
                   dict(row,clip='03.mp4',full_player=False),dict(row,clip='04.mp4',clip_frame=10)]
            (folder/'contacts.json').write_text(json.dumps(items))
            p=np.ones((25,33,3))
            p[:,:,1]=np.arange(33)
            p[:,16,0]=np.arange(25)
            for n in ('01','04'):
                np.save(folder/(n+'.npy'),p)
            (x,y,g),audit=prepare(folder,['drop'])
            self.assertEqual(x.shape,(1,12,24))
            self.assertEqual(list(y),['drop'])
            self.assertEqual(list(g),[-1])
            self.assertGreater(x[0,-1,10],x[0,0,10])
            self.assertEqual(list(audit.values()).count('included'),1)

    def test_white_flight(self):
        frames=np.zeros((15,360,640,3),np.uint8)
        for i,frame in enumerate(frames):
            frame[80:83,100+i*6:103+i*6]=255
            frame[110:113,100:103]=255
        track=track_frames(frames,15)
        self.assertGreater(len(track),6)
        self.assertEqual(tuple(track[7]),(143,81))
