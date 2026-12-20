"""Frozen Meta V-JEPA 2.1 ViT-L/16 at 384px for offline probe experiments."""
import torch

NAME = "vjepa2_1_vit_large_384"


def load_ema(model, checkpoint):
    """Load only the released student EMA. Refuse partial or ambiguous loads."""
    state = {}
    for name, tensor in checkpoint['ema_encoder'].items():
        key = name.removeprefix('module.').removeprefix('backbone.')
        if key in state:
            raise ValueError(f'Duplicate encoder key {key}')
        state[key] = tensor
    last = f'norms_block.{len(model.norms_block)-1}.'
    for suffix in ('weight', 'bias'):
        key = last + suffix
        if key not in state or not torch.isfinite(state[key]).all():
            raise ValueError(f'Missing or invalid final normalization {key}')
    model.load_state_dict(state, strict=True)
    norm = model.norms_block[-1]
    for suffix in ('weight', 'bias'):
        param = getattr(norm, suffix)
        if not torch.equal(param, state[last + suffix].to(param)):
            raise ValueError(f'Final normalization {suffix} did not load')


def pooled_feature(tokens):
    if tokens.ndim != 3 or tokens.shape[0] != 1 or tokens.shape[2] != 1024:
        raise ValueError('Expected final encoder tokens [1, N, 1024]')
    tokens = tokens.float()
    energy = tokens.square().mean(dim=(0, 1))
    share = (energy.max() / energy.sum()).item()
    if not 0 < share < .5:
        raise ValueError(f'Invalid tokens or dominant channel ({share:.1%} of energy)')
    return tokens.mean(dim=1)[0].cpu().numpy(), share


class DistilledEncoder:
    def __init__(self, repo, path, device='cpu'):
        # The caller supplies a local reviewed checkout. Do not load a remote
        # hub entry, or allow Hub to pick its own weights.
        model, predictor = torch.hub.load(str(repo), NAME, source='local', pretrained=False)
        del predictor
        load_ema(model, torch.load(path, map_location='cpu', weights_only=True))
        self.model = model.eval().requires_grad_(False).to(device)
        self.device = device
        self.last = None
        self.model.norms_block[-1].register_forward_hook(self.capture)

    def capture(self, module, inputs, output):
        self.last = output

    @torch.inference_mode()
    def temporal(self, frames):
        if frames.shape != (16,384,384,3):
            raise ValueError('Expected 16 RGB frames at 384px')
        x = torch.from_numpy(frames).permute(3,0,1,2).float().to(self.device) / 255.
        mean = x.new_tensor([.485,.456,.406])[:,None,None,None]
        std = x.new_tensor([.229,.224,.225])[:,None,None,None]
        self.last = None
        tokens = self.model(((x-mean)/std)[None], training=False)
        if self.last is None or not torch.equal(tokens, self.last):
            raise ValueError('Encoder bypassed the final normalization')
        self.last = None
        _, self.channel_share = pooled_feature(tokens)
        return temporal_pool(tokens)

    def __call__(self, frames):
        return self.temporal(frames).mean(axis=0)


def temporal_pool(tokens):
    # Eight consecutive pairs of frames, each with 24 by 24 spatial patches.
    if tokens.shape != (1, 8*24*24, 1024):
        raise ValueError('Unexpected V-JEPA 2.1 temporal layout')
    return tokens.float().reshape(8, 24*24, 1024).mean(dim=1).cpu().numpy()
