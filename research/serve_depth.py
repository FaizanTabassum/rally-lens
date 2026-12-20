"""Conditional short/long serve classifier. Depth cues for a calibrated 360p shuttle map."""
import numpy as np

from research import red_flight
from research.court_transfer import motion


def rows(poses):
    return [dict(features={f'm{i}': value for i, value in enumerate(x)}, flight={})
            for x in motion(poses)]


def sample(root, name):
    with np.load(root / (name + '.npz')) as z:
        idx = np.isin(z['y'], ['short serve', 'long serve'])
        x = z['x'][idx]
        if x.ndim == 2:
            x = x[:, :288].reshape(-1, 24, 12).transpose(0, 2, 1)
        return rows(x), z['y'][idx] == 'long serve', set(z['g'])


def measure(y, scores, threshold):
    correct = (scores >= threshold) == y
    return dict(short=int(correct[~y].sum()), short_total=int((~y).sum()),
                long=int(correct[y].sum()), long_total=int(y.sum()),
                accuracy=float(correct.mean()),
                balanced=float((correct[y].mean() + correct[~y].mean()) / 2))


def train(root):
    x, y, train_groups = sample(root, 'strokes/checked')
    val, vy, valid_groups = sample(root, 'val')
    test, ty, test_groups = sample(root, 'test')
    if train_groups & (valid_groups | test_groups) or valid_groups & test_groups:
        raise ValueError('Serve splits must contain different matches')
    model = red_flight.forest(x, y.astype(int), list(x[0]['features']), contact=True)
    def predict(items):
        return np.array([red_flight.vote(r, model)[1] for r in items])
    scores = predict(val)
    grid = [i / 100 for i in range(10, 61, 5)]
    threshold = max(grid, key=lambda t: (measure(vy, scores, t)['balanced'], t))
    model['threshold'] = threshold
    report = dict(matches=[len(g) for g in (train_groups, valid_groups, test_groups)],
                  train=dict(short=int((~y).sum()), long=int(y.sum())), threshold=threshold,
                  validation=measure(vy, scores, threshold), test=measure(ty, predict(test), threshold))
    return model, report


def depth(row, model):
    if row['overlap'] or not row['features']['aligned'] or len(row['vectors']) < 2:
        return None
    x = np.stack(row['vectors'])[:, :288].reshape(-1, 24, 12).transpose(0, 2, 1)
    if not np.isfinite(x).all():
        return None
    votes = [red_flight.vote(r, model)[1] for r in rows(x)]
    return round(float(np.mean(votes)), 4)


def variation(e):
    """Review cue only. A projected apex cannot establish landing depth."""
    f = e['flight']
    if not (e.get('release') and e.get('racket') and e.get('observed')
            and not e['overlap'] and f['duration'] >= .30 and f['shoe_support'] >= .9
            and f['launch'] and abs(f['travel']) >= 25 and f['rise'] >= 25):
        return 'Review'
    reach = 160 - f['apex']  # tape on this fixed view, in shuttle-map pixels
    if -4 <= reach <= 25:
        if abs(f['vx']) > 400 and abs(f['slope']) < .4:
            return 'Drive candidate'
        if f['speed'] < 380:
            return 'Low / short candidate'
    if reach >= 60 and f['slope'] < -.55:
        if e.get('serve_pose') == 'short' and f['speed'] > 350:
            return 'Flick candidate'
        if e.get('serve_pose') == 'long' and e.get('swing_side') == 'Forehand':
            return 'High / long candidate'
        return 'High arc, check flick'
    return 'Review'
