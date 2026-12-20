import unittest

import torch
from torch import nn

from research.distilled import load_ema, pooled_feature


class TestDistilled(unittest.TestCase):
    def test_final_block(self):
        model = nn.Module()
        model.norms_block = nn.ModuleList([nn.LayerNorm(4), nn.LayerNorm(4)])
        state = {'module.backbone.'+k: v.clone() for k, v in model.state_dict().items()}
        key = 'module.backbone.norms_block.1.weight'
        state[key].fill_(2)
        load_ema(model, {'ema_encoder':state})
        self.assertTrue(torch.equal(model.norms_block[-1].weight,state[key]))
        with self.assertRaises(KeyError):
            load_ema(model, {'encoder':state})
        state[key][0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'final normalization'):
            load_ema(model, {'ema_encoder':state})
        del state[key]
        with self.assertRaisesRegex(ValueError, 'final normalization'):
            load_ema(model, {'ema_encoder':state})

    def test_channel_dominance(self):
        tokens = torch.ones(1,8,1024)
        embedding, share = pooled_feature(tokens)
        self.assertEqual(share, 1/1024)
        self.assertEqual(embedding.shape, (1024,))
        tokens[:,:,9] = 100
        with self.assertRaisesRegex(ValueError, 'dominant'):
            pooled_feature(tokens)
        with self.assertRaises(ValueError):
            pooled_feature(torch.zeros_like(tokens))
