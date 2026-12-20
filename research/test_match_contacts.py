import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.match_contacts import features, fit, fuse, load, rallies, score, subset
from research.match_observe import yellow
from research.match_review import review_path, windows


def event(t,side):
    return dict(seconds=t,side=side,near_score=.9 if side=='near' else .1,score=.9)


class TestMatch(unittest.TestCase):
    def test_half_open_time(self):
        points=np.array([[30.,1],[31,2],[32,3]])
        np.testing.assert_array_equal(subset(points,30,2),[[0.,1],[1,2]])
        self.assertEqual(points[0,0],30)

    def test_color_requires_motion(self):
        img=np.zeros((90,160,3),'uint8')
        img[10:16,60:66]=(0,240,240)
        rows=list(yellow(img,img))
        self.assertEqual(len(rows),1)
        points=np.array([(k,*rows[0]) for k in range(8)])
        xy,_,_=fuse(np.zeros((4,3)),points)
        self.assertFalse(np.isfinite(xy).any())

    def test_fill_from_colour(self):
        peaks=np.array([[22.,30,.9],[26.,30,.8],[30.,30,.9]])
        points=np.array([[k,20+k*2,30,4,4,150,230,90,.8] for k in range(6)])
        xy,_,_=fuse(peaks,points)
        # The leading edge has no preceding tracking anchor.
        self.assertTrue(np.isnan(xy[0]).all())
        np.testing.assert_allclose(xy[1:,0],points[1:,1])

    def test_linear_intercept(self):
        xy=np.array([(k*2,k*3) for k in range(19)],float)
        xy[11]=np.nan
        a,v,e,n=fit(xy,np.arange(1,7))
        np.testing.assert_allclose(a[9],(18,27))
        np.testing.assert_allclose(v[9],(2,3))
        self.assertAlmostEqual(e[9],0)
        self.assertEqual(n[9],5)

    def test_one_to_one_and_side(self):
        ref=[event(10,'near'),event(11,'far')]
        preds=[event(10.15,'far'),event(10.08,'far'),event(11.151,'far')]
        self.assertEqual(score(ref,preds)['matches'],[(0,1)])
        self.assertEqual(score(ref,preds,True)['correct'],0)
        self.assertEqual(score(ref,[])['missed'],2)

    def test_odd_length_and_no_future_audio(self):
        start=100*60
        scan=dict(times=[100],peaks=np.zeros((40,3)),cuts=[])
        obs=dict(gray=np.zeros((start+80,45,80),'uint8'),audio=np.zeros((start+81,4)),
                 yellow=np.empty((0,9)))
        obs['audio'][-1]=40
        self.assertFalse(features(scan,obs)['features']['high5'].any())
        obs['gray']=obs['gray'][:-1]
        d=features(scan,obs)
        self.assertEqual(len(d['frame']),79)
        self.assertTrue(all(len(x)==79 and np.isfinite(x).all() for x in d['features'].values()))

    def test_turns_use_soft_alternation(self):
        rows=[event(1,'near'),event(1.42,'near'),event(1.88,'near'),event(6,'near')]
        rows[1]['near_score']=.51
        out=rallies(rows,.4)
        self.assertEqual([r['side'] for r in out],['near','far','near'])
        self.assertEqual(rows[1]['side'],'near')
        self.assertEqual([r['opener'] for r in out],[True,False,False])

    def test_reject_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            np.savez(root/'observations.npz',src='source')
            for name in ('one','two'):
                (root/name).mkdir()
                np.savez(root/name/'scan.npz',source='source',fps=30,native=60,times=[2],
                         peaks=np.zeros((2,3)))
            with self.assertRaisesRegex(ValueError,'Overlapping'):
                load(root,['one','two'])

    def test_review_keeps_isolated_extras(self):
        rows=[{'frame60':x} for x in (12,34,489)]
        self.assertEqual(windows(rows,10,500),[[10,95],[439,500]])

    def test_replay_requires_one_moving_spot_and_keeps_training_path(self):
        xy=np.array([[k*5.,70.] for k in range(9)])
        xy[4]=np.nan
        spot=[4,21,71,4,4,110,200,30,.8]
        path,added=review_path(xy,np.array([spot]),[])
        self.assertEqual(np.flatnonzero(added).tolist(),[4])
        np.testing.assert_array_equal(path[4],[21,71])
        self.assertTrue(np.isnan(xy[4]).all())
        slow=xy.copy()
        slow[:,0]=np.arange(len(slow))+16.
        slow[4]=np.nan
        self.assertFalse(review_path(slow,np.array([spot]),[])[1].any())
        still=spot.copy()
        still[7]=0
        for rows,cuts in [([spot],[4]),([spot,spot],[]),([still],[]),
                          ([[4,55,*spot[2:]]],[]),([[3,16,*spot[2:]]],[]),([],[])]:
            path,added=review_path(xy,np.asarray(rows).reshape(-1,9),cuts)
            self.assertFalse(added.any())
            np.testing.assert_equal(path,xy)


if __name__=='__main__':unittest.main()
