import csv,tempfile,unittest
from pathlib import Path

import numpy as np
from research.probe import benchmark,clip,manifest


class TestProbe(unittest.TestCase):
    def test_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            p=root/'labels.csv'
            def write(overlap=False):
                with p.open('w',newline='') as f:
                    w=csv.writer(f)
                    w.writerow('video contact_s match player split stroke reviewed x1 y1 x2 y2'.split())
                    for part in ('train','val','test'):
                        for i,shot in enumerate(('smash','clear')):
                            w.writerow([part+'.mp4',1+i,part,'same' if overlap else part,part,shot,True,0,0,1,1])
                    w.writerow(['ignored',0,'','','','',False])
            write()
            rows=manifest(p)
            self.assertEqual(len(rows),6)
            y=np.array([r['shot'] for r in rows])
            split=np.array([r['split'] for r in rows])
            x=np.array([[1,0],[0,1]]*3)
            result=benchmark(dict(video=x,pose=x,fusion=np.column_stack((x,x))),y,split,root)
            self.assertEqual(result['results']['video']['accuracy'],1)
            self.assertEqual(result['results']['late_fusion']['accuracy'],1)
            write(True)
            with self.assertRaisesRegex(ValueError,'cross-split'):manifest(p)

    def test_crop(self):
        import cv2
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'example.avi'
            writer=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'MJPG'),30,(96,48))
            for i in range(60):
                a=np.zeros((48,96,3),np.uint8);a[:,:48,2]=i*4
                writer.write(a)
            writer.release()
            rgb=clip(p,1,(0,0,.5,1))
            self.assertEqual(rgb.shape,(16,256,256,3))
            self.assertGreater(rgb[-1,0,0,0],rgb[0,0,0,0])
            with self.assertRaises(ValueError):clip(p,.1,(0,0,1,1))
