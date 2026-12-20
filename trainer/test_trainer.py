import tempfile, unittest
from pathlib import Path
from server import Store
from model import fit
from unittest.mock import patch

class TestTrainer(unittest.TestCase):
    def test_pending_and_undo(self):
        with tempfile.TemporaryDirectory() as root:
            store=Store(Path(root),'missing')
            row=dict(source=store.api('queue',{})['ids'][0],t=3.,player='Near',hand='Right',view='Rear',shot='Hit')
            self.assertEqual(store.save(row)['usable'],0)
            self.assertEqual(store.save(row)['saved'],1)
            self.assertEqual(store.api('undo',{})['saved'],0)
            with patch.dict('os.environ',YOUTUBE_API_KEY='fake'),patch('server.search',return_value=(['abcdefghijk'],'next')):
                self.assertIn('abcdefghijk',store.api('more',{})['ids'])
    def test_fit(self):
        rows=[dict(source='demo',shot=k,x=[n]*20) for k,n in [('Clear',1),('Drop',-1)] for i in range(3)]
        self.assertIsNone(fit(rows[:-1],'v'))
        self.assertEqual(fit(rows,'v')['examples'],6)

    def test_team(self):
        from team import merge
        with tempfile.TemporaryDirectory() as root:
            store=Store(Path(root),'missing')
            item=dict(video='abcdefghijk',ms=3100,shot='Serve',player='Near',hand='Unknown',view='Rear')
            self.assertTrue(merge(store,[item,item]))
            self.assertFalse(merge(store,[item]))
            self.assertEqual(store.api('undo',{})['saved'],1)
            self.assertEqual(store.rows()[0]['t'],3.1)
            self.assertIsNone(store.rows()[0]['x'])
