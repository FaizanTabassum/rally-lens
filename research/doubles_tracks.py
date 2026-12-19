"""Calibrated doubles tracking. IDs are confined to a rally and gaps stay empty."""
import hashlib
import json
import cv2
import numpy as np

from research.court_tracking import transform
from research.doubles_scan import HZ, CROPS, DETAIL
from research.red_evaluate import sources

SLOTS = ('far1', 'far2', 'near1', 'near2')


def detections(batch, matrix, profile):
    """Merge measurements of a single visible person from overlapping crops."""
    found = []
    for row in batch:
        p = row[5:].reshape(33, 3)
        if not np.isfinite(p).all() or p[27:, 2].mean() < .56 or min(p[27:29, 2]) < .4:
            continue
        center = p[[11, 12, 23, 24], :2].mean(0)
        scale = np.linalg.norm(p[11:13, :2].mean(0) - p[23:25, :2].mean(0))
        feet = p[29:, :2].mean(0) + [0, .11*scale]
        if not .85*scale < feet[1]-center[1] < 3*scale:
            continue
        point = transform([feet], matrix)[0]
        x, y = point
        if not -.45 < x < 6.55 or not -.4 < y < 13.85 or abs(y-6.7) < .15:
            continue
        side = 'far' if y < 6.7 else 'near'
        if profile == 'personal':
            if side == 'far' and (scale > 48 or feet[0] < 444):
                continue
            if side == 'near' and scale < 33:
                continue
        elif (side == 'far' and scale > 47) or (side == 'near' and scale < 35):
            continue
        quality = float(p[27:, 2].mean() + .2*p[[11, 12, 23, 24], 2].mean())
        found.append(dict(side=side, xy=point, foot=feet, center=center, scale=scale,
                          pose=p, shirt=row[2:5], quality=quality))
    selected = []
    for d in sorted(found, key=lambda item: -item['quality']):
        if not any(np.linalg.norm(d['center']-v['center']) < .86*max(d['scale'], v['scale'])
                   for v in selected):
            selected.append(d)
    return selected


def red_rows(root, r, count, src):
    name = r['clip']
    work = sources(root, name, name == 'closing')[0]
    with np.load(work/'red'/(name+'.npz')) as z:
        if z['source'].item() != src:
            raise ValueError('Different footwear recording')
        raw, hz, start = z['raw'], float(z['hz']), float(z['start'])
    out = []
    for t in r['start'] + np.arange(count)/HZ:
        k = round((t-start)*hz)
        sample = raw[max(0, k-2):k+3]
        good = sample[(sample[:, 9] == 1) & (sample[:, 7] > .11)]
        out.append(np.median(good, axis=0) if len(good) >= 3 else None)
    return out


def shoe_pairs(frame, matrix, background):
    """Anchor feet by paired red shoes or white socks over dark shoes on green court."""
    b, g, r = np.moveaxis(frame[292:392, :510].astype('i2'), 2, 0)
    masks = [(r > g+52) & (r > b+42) & (r > 114),
             (b > 135) & (g > 159) & (r > 154) & (g-r < 30) & (g-b < 44),
             (b > 125) & (g > 145) & (r > 135) & (g-r < 38) & (g-b < 49)]
    result = {}
    red = []
    for mode, mask in enumerate(masks):
        slot, lift = ('far2', 9) if mode else ('far1', 4)
        if slot in result:
            continue
        _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype('uint8'))
        spots = []
        for box, pt in zip(stats[1:], centers[1:]):
            _, _, width, height, area = box
            if not 8 <= area <= 210 or width > 23 or height > 19 or width < 3:
                continue
            foot = pt + [0, 292+lift]
            x, y = transform([foot], matrix)[0]
            if not -.20 <= x <= 6.30 or not -.30 <= y <= 6.6:
                continue
            i, j = np.rint(pt).astype(int)
            if mode == 1:
                if height < 4 or height > 12 or i < 45 or j < 12:
                    continue
                if any(np.linalg.norm(foot-q) <= 12 for q in red):
                    continue
                patch = frame[295+j:301+j, i-3:i+4]
                blue, green, crimson = np.median(patch, axis=(0, 1))
                if blue < 70 or green > 165 or crimson-green > 48 or green-crimson > 44:
                    continue
            elif mode == 2:
                # Dim socks can resemble floor markings. Require foreground evidence.
                if background is None or not 4 <= height <= 13 or not 45 <= i <= 455 or not 12 <= j <= 92:
                    continue
                if width > 16 or area < 12:
                    continue
                if any(np.linalg.norm(foot-q) < 13 for q in red):
                    continue
                patch_diff = cv2.absdiff(frame[288+j:298+j, i-4:i+5], background[108+j:118+j, i-4:i+5])
                if patch_diff.max(axis=2).mean() < 29:
                    continue
                # A pale ankle must sit immediately above a darker shoe surrounded by floor.
                patch = frame[295+j:302+j, i-5:i+6].astype('i2')
                blue, green, crimson = np.moveaxis(patch, 2, 0)
                dark = (blue > 53) & (green < 148) & (abs(green-crimson) < 39) & (crimson-blue < 54)
                ankle = frame[282+j:290+j, i-6:i+7].astype('i2')
                skin = (ankle[:, :, 2]-ankle[:, :, 0] > 13) & (ankle[:, :, 1] < 168)
                if dark.sum() < 10 or skin.sum() < 10 or (crimson > green+54).sum() > 3:
                    continue
                bg = frame[302+j:312+j, i-10:i+11].astype('i2')
                if (bg[:, :, 1]-bg[:, :, 2] > 40).mean() < .28:
                    continue
            else:
                red.append(foot)
            spots.append(foot)
        pairs = []
        for i, p in enumerate(spots):
            for q in spots[:i]:
                dx, dy = abs(p-q)
                if mode == 2 and abs(p[1]-q[1]+.09*(p[0]-q[0])) >= 12:
                    continue
                if 9 <= dx <= 104 and dy <= 21:
                    pairs.append((p+q)*.5)
        if len(pairs) == 1:
            result[slot] = pairs[0]
    return result


def assign(found, red, previous, profile, k, matrix, shoes):
    frame = {}
    for side in ('far', 'near'):
        candidates = [d for d in found if d['side'] == side]
        a, b = side+'1', side+'2'
        if profile == 'personal' and side == 'far':
            if red is None:
                continue
            def error(d):
                return (np.linalg.norm(d['center']-red[4:6]) +
                        .6*np.linalg.norm(d['foot']-red[:2])) / red[6]
            candidates.sort(key=error)
            if candidates and error(candidates[0]) <= 1.25:
                if len(candidates) > 1 and error(candidates[1])-error(candidates[0]) < .3:
                    continue
                frame[a] = candidates.pop(0)
            elif red[2] >= 12:
                foot = red[:2]+[0, 4]
                xy = transform([foot], matrix)[0]
                if 0 <= xy[0] <= 6.1 and 0 <= xy[1] <= 6.55:
                    frame[a] = dict(xy=xy, foot=foot, center=red[4:6], scale=red[6],
                                    shirt=None, pose=None)
            if a not in frame:
                continue
            others = [v for v in candidates if np.linalg.norm(v['center']-red[4:6]) > red[6]]
            if len(others) == 1:
                frame[b] = others[0]
            continue
        # The second profile has distinct red/black and blue/grey jerseys.
        if profile == 'match':
            if side == 'far':
                for slot, foot in shoes.items():
                    ref = min(candidates, key=lambda d: np.linalg.norm(d['foot']-foot), default=None)
                    if ref is not None and np.linalg.norm(ref['foot']-foot) < 25:
                        candidates = [d for d in candidates if d is not ref]
                        frame[slot] = dict(ref, xy=transform([foot], matrix)[0], foot=foot)
                    else:
                        frame[slot] = dict(foot=foot, xy=transform([foot], matrix)[0],
                                           pose=None, shirt=None, center=foot-[0, 56], scale=28)
            for d in candidates:
                blue, green, red_value = d['shirt']
                if side == 'near':
                    slot = b if red_value > blue+48 and red_value > green+48 else a
                    if slot == a and max(blue, green, red_value) > 105:
                        continue
                else:
                    slot = a if blue > red_value+22 and blue > green+10 else b
                if slot not in frame and not any(np.linalg.norm(d['foot']-q['foot']) < 28
                                                 for s, q in frame.items() if s.startswith(side)):
                    frame[slot] = d
            continue
        if len(candidates) > 2:
            continue
        # Near-team identity on personal clips is used only inside the rally.
        choices = []
        for slot in [a, b]:
            last = previous.get(slot)
            for i, d in enumerate(candidates):
                cost = 1. if slot == a else 1.01
                if last and k-last[0] <= 3:
                    prior = last[1]
                    color = np.linalg.norm(prior['shirt']-d['shirt'])
                    distance = np.linalg.norm(prior['xy']-d['xy'])
                    if color > 100 or distance > 1.4 + .9*(k-last[0]):
                        continue
                    cost = distance/3 + color/100
                choices.append((cost, slot, i))
        taken = set()
        for _, slot, i in sorted(choices):
            if slot not in frame and i not in taken:
                frame[slot] = candidates[i]
                taken.add(i)
    for slot, d in frame.items():
        previous[slot] = k, d
    return frame


def stabilize(frames):
    """Keep only supported floor observations. Never fill a missing pose."""
    stable = []
    for k, frame in enumerate(frames):
        kept = {}
        for slot, d in frame.items():
            around = [frames[i][slot] for i in range(max(0, k-1), min(len(frames), k+2))
                      if slot in frames[i] and np.linalg.norm(frames[i][slot]['xy'] - d['xy']) <= 1.6]
            if len(around) >= 2:
                xy = np.median([q['xy'] for q in around], axis=0)
                kept[slot] = dict(d, xy=xy)
        stable.append(kept)
    return stable


def track(root, profile, r, matrix, background=None):
    base = root/'phase13/scans'
    with np.load(base/(r['id']+'.npz')) as z, np.load(base/(r['id']+'-detail.npz')) as detail:
        key = z['key'].item()
        src, _, start, end, camera, rate, crops = json.loads(key)
        if ([start, end, camera, rate, crops] != [r['start'], r['end'], profile, HZ,
                [list(row) for row in CROPS[profile]]] or
                json.loads(detail['key'].item()) != [key, [list(row) for row in DETAIL[profile]], .25, .35]):
            raise ValueError('Stale observations for ' + r['id'])
        rows = np.vstack([z['rows'], detail['rows']])
        count = len(z['offsets'])-1
        if profile == 'match':
            data, offsets = z['images'], z['offsets']
    if profile == 'match':
        with np.load(base/(r['id']+'-focus.npz')) as z:
            focus_key = json.loads(z['key'].item())
            if (focus_key[0] != key or background is None or
                    focus_key[1] != hashlib.sha256(background.tobytes()).hexdigest()):
                raise ValueError('Stale crowd observations')
            rows = np.vstack([rows, z['rows']])
    refs = red_rows(root, r, count, src) if profile == 'personal' else [None]*count
    frames, history = [], {}
    for k, ref in enumerate(refs):
        found = detections(rows[rows[:, 0] == k], matrix, profile)
        shoes = {}
        if profile == 'match':
            view = cv2.imdecode(data[offsets[k]:offsets[k+1]], cv2.IMREAD_COLOR)
            shoes = shoe_pairs(view, matrix, background)
        frames.append(assign(found, ref, history, profile, k, matrix, shoes))
    return stabilize(frames)
