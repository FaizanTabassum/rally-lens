"""Train a temporal phone candidate and fold normalization into plain JS weights."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.metrics import f1_score
from train_mobile import split, threadpool_limits


def dataset(root, extra=None):
    cached = {}
    for name in ('train', 'val', 'test'):
        with np.load(root / (name + '.npz'), allow_pickle=False) as part:
            cached[name] = part['x'], part['y'], None, part['g']
    parts = split(cached, root)
    if extra:
        with np.load(extra, allow_pickle=False) as data:
            if (data['g'] >= 0).any() or not np.isin(data['y'], parts[0][1]).all():
                raise ValueError('Expected external examples with negative group IDs and known labels')
            parts[0] = tuple(np.concatenate([a, data[k]]) for a, k in zip(parts[0], 'xyg'))
    return parts


def motion_windows(paths):
    """Read explicitly selected training inputs, using the centre of each timing triplet."""
    windows = []
    for path in paths:
        with np.load(path, allow_pickle=False) as source:
            if 'y' in source:
                raise ValueError(f'{path} contains labels. Use a separate unlabelled training archive.')
            x = source['x']
            if x.ndim == 4 and x.shape[1:] == (3, 12, 24):
                x = x[:, 1]
            if x.ndim != 3 or x.shape[1:] != (12, 24) or not len(x) or not np.isfinite(x).all():
                raise ValueError(f'Invalid motion windows in {path}')
            windows.append(x)
    return np.concatenate(windows) if windows else None


class Block(nn.Module):
    def __init__(self, inputs, width, dropout):
        super().__init__()
        self.linear = nn.Linear(3 * inputs, width, bias=False)
        self.norm = nn.BatchNorm1d(width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        frames = torch.cat((x[:, :-2], x[:, 1:-1], x[:, 2:]), dim=2)
        y = self.linear(frames)
        return self.drop(self.norm(y.flatten(0, 1)).relu().reshape_as(y))

    def fold(self):
        bn = self.norm
        gain = bn.weight / (bn.running_var + bn.eps).sqrt()
        return self.linear.weight.T * gain, bn.bias - bn.running_mean * gain


def augment(x, jitter):
    # Mimic imperfect contact timing and bounding-box scale at inference.
    if jitter:
        t = torch.arange(12)[None, :] + (torch.rand(len(x), 1) - .5) * 2 * jitter
        t = t.clamp(0, 11)
        lo = t.long()
        row = torch.arange(len(x))[:, None]
        x = torch.lerp(x[row, lo], x[row, (lo + 1).clamp(max=11)], (t - lo).unsqueeze(-1))
    return x * (1 + .045 * torch.randn(len(x), 1, 1)) + .004 * torch.randn_like(x)


def vary_view(x):
    """Apply one mild camera tilt and aspect change to an entire hip-centred clip."""
    points = x.reshape(len(x), -1, 2)
    tilt = torch.randn(len(x)) * .045
    aspect = 1 + torch.randn(len(x)) * .07
    c, s = tilt.cos(), tilt.sin()
    matrix = torch.stack((aspect*c, aspect*s, -s, c), dim=1).reshape(-1, 2, 2)
    return torch.bmm(points, matrix).reshape_as(x)


def train(parts, out, seed=41, jitter=.45, epochs=40, width=96, motion=None, *,
          soft_targets=None, camera=False):
    torch.manual_seed(seed)
    (x, y, _), (v, vy, _), _ = parts
    labels = np.unique(y)
    x, v = [torch.as_tensor(a, dtype=torch.float32) for a in (x, v)]
    mean, scale = x.mean((0, 1)), x.std((0, 1)).clamp_min(.01)
    y, vy = [torch.from_numpy(np.searchsorted(labels, a)) for a in (y, vy)]
    if camera and x.shape[2] != 24:
        raise ValueError('View augmentation requires raw joint pairs')
    if soft_targets is not None:
        target = torch.as_tensor(soft_targets, dtype=torch.float32)
        if (target.shape != (len(x), len(labels)) or (target < 0).any()
                or not torch.allclose(target.sum(1), torch.ones(len(x)), atol=1e-5)):
            raise ValueError('Invalid training probabilities')
        y = .6 * nn.functional.one_hot(y, len(labels)) + .4 * target
    v = ((v - mean) / scale).clamp(-6, 6)
    net = nn.Sequential(Block(x.shape[2], width, .15), Block(width, width, .2),
                        Block(width, width, .3), nn.Flatten(), nn.Linear(6 * width, len(labels)))
    params = list(net.parameters())
    if motion is not None:
        motion = torch.as_tensor(motion, dtype=torch.float32)
        if motion.ndim != 3 or motion.shape[1:] != x.shape[1:] or not len(motion) or not torch.isfinite(motion).all():
            raise ValueError('Expected finite, unlabelled 12-frame pose windows')
        motion = ((motion - mean) / scale).clamp(-6, 6)
        encoder = net[:-1]
        decoder = nn.Linear(6 * width, 12 * x.shape[2])
        params.extend(decoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.00015)
    loss = nn.CrossEntropyLoss()
    best = -1
    for epoch in range(1, epochs + 1):
        net.train()
        batches = torch.randperm(len(x)).split(256)
        if motion is not None:
            unlabelled = torch.randperm(len(motion)).tensor_split(len(batches))
        for step, idx in enumerate(batches):
            inputs = vary_view(x[idx]) if camera else x[idx]
            batch = ((augment(inputs, jitter) - mean) / scale).clamp(-6, 6)
            optimizer.zero_grad()
            objective = loss(net(batch), y[idx])
            if motion is not None and len(unlabelled[step]):
                # Learn to restore three hidden frames. Only labelled data sets
                # the running statistics used by the deployed stroke classifier.
                target = motion[unlabelled[step]]
                start = torch.randint(10, (len(target), 1, 1))
                offset = torch.arange(12)[None, :, None] - start
                hidden = (offset >= 0) & (offset < 3)
                encoder.eval()
                latent = encoder(target.masked_fill(hidden, 0))
                restored = decoder(latent).reshape_as(target)
                error = (restored - target).square().masked_fill(~hidden, 0)
                objective = objective + .15 * error.sum() / (len(target) * 3 * x.shape[2])
                encoder.train()
            objective.backward()
            optimizer.step()
        schedule.step()
        net.eval()
        with torch.no_grad():
            z = torch.cat([net(b) for b in v.split(512)])
            score = float(f1_score(vy.numpy(), z.argmax(1).numpy(), average='macro'))
            if score > best:
                best = score
                # Select temperature on validation cross-entropy before touching test.
                temperature = min(np.linspace(.6, 2.5, 96), key=lambda t: loss(z / t, vy).item())
                params = [block.fold() for block in net[:3]]
                params.append((net[-1].weight.T / temperature, net[-1].bias / temperature))
                model = dict(kind='tcn', mean=mean.tolist(), scale=scale.tolist(),
                             labels=labels.tolist(), members=[[[w.tolist(), b.tolist()] for w, b in params]])
                chosen = dict(epoch=epoch, macro_f1=best, temperature=temperature,
                              seed=seed, jitter=jitter, epochs=epochs, width=width)
                expected = (z / temperature).numpy()
            if epoch % 5 == 0:
                print(epoch, round(score, 4), chosen, flush=True)
    model['version'] = hashlib.sha256(json.dumps(model).encode()).hexdigest()[:12]
    out.mkdir(parents=True, exist_ok=True)
    (out / 'mobile.json').write_text(json.dumps(model, separators=(',', ':'), allow_nan=False))
    if camera or soft_targets is not None:
        chosen.update(camera=camera, distilled=soft_targets is not None)
    (out / 'validation.json').write_text(json.dumps(chosen, indent=2))
    np.save(out / 'validation_logits.npy', expected)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--extra', type=Path)
    parser.add_argument('--motion', type=Path, nargs='+', default=[],
                        help='Unlabelled training-only NPZ files with 12-frame pose windows')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=41)
    parser.add_argument('--jitter', type=float, default=.45)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(2):
        train(dataset(args.data, args.extra), args.out, args.seed, args.jitter,
              motion=motion_windows(args.motion))
