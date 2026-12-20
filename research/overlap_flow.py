"""Reacquire feet through short pose gaps using evidence from both directions."""
import cv2
import numpy as np

from research.court_tracking import transform
from research.doubles_tracks import SLOTS
from research.red_track import feet


def follow(images, start, stop, foot, radius):
    """Track lower-leg corners. Reject poor forward/backward consistency per step."""
    x, y = np.rint(foot).astype(int)
    mask = np.zeros_like(images[start])
    cv2.rectangle(mask, (x-radius, y-radius), (x+radius, y+2), 255, -1)
    points = cv2.goodFeaturesToTrack(images[start], 40, .016, 3, mask=mask, blockSize=5)
    if points is None:
        return {}
    origin = points.copy()
    result = {}
    step = 1 if stop > start else -1
    settings = dict(winSize=(17, 17), maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, .03))
    for i in range(start, stop, step):
        if len(points) < 4:
            break
        a, b = images[i], images[i+step]
        next_pts, ok, err = cv2.calcOpticalFlowPyrLK(a, b, points, None, **settings)
        reverse, reverse_ok, _ = cv2.calcOpticalFlowPyrLK(b, a, next_pts, None, **settings)
        good = (ok & reverse_ok).ravel().astype(bool)
        good &= (np.linalg.norm(reverse-points, axis=2) < 1.5).ravel() & (err.ravel() < 24)
        origin, points = origin[good], next_pts[good]
        if len(points) < 4:
            break
        offsets = (points-origin)[:, 0, :]
        center = np.median(offsets, axis=0)
        keep = np.linalg.norm(offsets-center, axis=1) < .55*radius
        if keep.sum() >= max(4, len(points)*.55):
            result[i+step] = foot+np.median(offsets[keep], axis=0)
    return result


def agree(left, right, side, matrix, others):
    if left is None or right is None:
        return None
    error = np.linalg.norm(left-right)
    if error > (17 if side == 'far' else 24):
        return None
    a, b, xy = transform([left, right, (left+right)/2], matrix)
    if not np.isfinite([a,b,xy]).all() or np.linalg.norm(a-b) > .85:
        return None
    if not -.25 <= xy[0] <= 6.35 or not -.2 <= xy[1] <= 13.6:
        return None
    if (xy[1]-6.7)*(1 if side == 'far' else -1) > -.2:
        return None
    foot = (left+right)*.5
    for other in others:
        if np.linalg.norm(foot-other['foot']) < 22 or np.linalg.norm(xy-other['xy']) < .65:
            return None
    return dict(foot=foot.round(1).tolist(), xy=xy.round(2).tolist(),
                method='two-way flow', disagreement_px=round(float(error), 1),
                pose_supported=False)


def recover(positions, images, indices, matrix, cuts):
    """Return separate evidence. Never feed estimates back as anchors."""
    recovered = [{} for _ in positions]
    for slot in SLOTS:
        observed = [k for k, frame in enumerate(positions) if slot in frame]
        side = slot[:-1]
        for a, b in zip(observed, observed[1:]):
            if not 2 <= b-a <= 5:
                continue
            start, end = indices[a], indices[b]
            if end >= len(images) or start < 0 or any(start < t <= end for t in cuts):
                continue
            u, v = positions[a][slot], positions[b][slot]
            if np.linalg.norm(np.subtract(u['xy'], v['xy'])) > (b-a)*1.25:
                continue
            radius = 27 if side == 'far' else 40
            before = follow(images, start, end, np.array(u['foot']), radius)
            after = follow(images, end, start, np.array(v['foot']), radius)
            for k in range(a+1, b):
                i = indices[k]
                others = [p for name, p in positions[k].items() if name.startswith(side)]
                item = agree(before.get(i), after.get(i), side, matrix, others)
                if item:
                    recovered[k][slot] = item
    for frame in recovered:
        for side in ('near', 'far'):
            a, b = side+'1', side+'2'
            if a in frame and b in frame:
                if (np.linalg.norm(np.subtract(frame[a]['xy'], frame[b]['xy'])) < .65 or
                        np.linalg.norm(np.subtract(frame[a]['foot'], frame[b]['foot'])) < 22):
                    del frame[a], frame[b]
    return recovered


class Window:
    def __init__(self, scan):
        self.data = scan['images']
        self.offsets = scan['offsets']

    def __len__(self):
        return len(self.offsets)-1

    def __getitem__(self, j):
        start, end = self.offsets[j:j+2]
        return cv2.imdecode(self.data[start:end], cv2.IMREAD_COLOR)


def red_fix(positions, images, indices, matrix, cuts=()):
    """Flag overlapping navy players when the visible feet belong to different depths."""
    flags, ambiguous = [], []
    for k, (pos, i) in enumerate(zip(positions, indices)):
        if i >= len(images) or 'far2' in pos or any(i-2 < c <= i+2 for c in cuts):
            continue
        raw = [feet(images[j]) for j in range(max(0,i-2), min(len(images),i+3))]
        valid = [row for row in raw if row and row[3] >= 10]
        if len(valid) < 3 or not raw[i-max(0,i-2)]:
            continue
        x,y,spread,count = np.median(valid, axis=0)
        if np.ptp([row[1] for row in valid]) > 9 or (max(row[2] for row in valid)>98):
            continue
        foot = np.array([x, y+4])
        xy = transform([foot], matrix)[0]
        if not .02 < xy[0] < 6.08 or not 0 < xy[1] < 6.55:
            continue
        if 'far1' in pos:
            dx, dy = pos['far1']['foot']-foot
            if abs(dx) > 61 or not pos['far1']['pose_supported'] or dy < 10:
                continue
            if dy < 14 or pos['far1']['xy'][1]-xy[1] < 1.:
                ambiguous.append((k, 'conflict', foot, xy))
                continue
            flags.append((k,'conflict',foot,xy))
        elif spread >= 12 and count >= 18:
            flags.append((k,'reacquired',foot,xy))
    strong = [k for k, reason, *_ in flags if reason=='conflict']
    return flags + [row for row in ambiguous if any(
        abs(j-row[0])<=2 and not any(min(indices[j],indices[row[0]]) < c <=
                                     max(indices[j],indices[row[0]]) for c in cuts) for j in strong)]


def track_window(r, scan, matrix, personal):
    # The 6 Hz and 30 Hz FFmpeg samples represent the middle of each time bin.
    indices = np.arange(len(r['positions']))*5+2
    positions = [dict(v) for v in r['positions']]
    changes = []
    if personal:
        for k, reason, foot, xy in red_fix(positions, Window(scan), indices, matrix, scan['cuts']):
            frame = positions[k]
            if reason == 'conflict':
                frame['far2'] = dict(frame['far1'], method='partner reassigned')
            frame['far1'] = dict(foot=foot.round(1).tolist(), xy=xy.round(2).tolist(),
                                 method='red shoes', pose_supported=False)
            changes.append(dict(frame=k, reason=reason))
        # A lone pose between two disambiguated overlaps can still belong to
        # the front player. Keep that measured partner, leave the rear slot open.
        anchors = sorted(v['frame'] for v in changes if v['reason']=='conflict')
        for a, b in zip(anchors, anchors[1:]):
            if b-a > 6 or any(indices[a] < t <= indices[b] for t in scan['cuts']):
                continue
            for k in range(a+1,b):
                p = positions[k]
                if 'far2' in p or 'far1' not in p or not p['far1']['pose_supported']:
                    continue
                foot = np.array(p['far1']['foot'])
                if all(np.linalg.norm(foot-positions[j]['far2']['foot']) <= 29 and
                       foot[1]-positions[j]['far1']['foot'][1] >= 10 for j in (a,b)):
                    p['far2'] = dict(p.pop('far1'), method='partner reassigned')
                    changes.append(dict(frame=k, reason='bracketed overlap'))
    gaps = recover(positions, grayscale(scan), indices, matrix, scan['cuts'])
    for frame, values in zip(positions, gaps):
        frame.update(values)
    return positions, changes


def grayscale(scan):
    b, o = scan['images'], scan['offsets']
    return [cv2.imdecode(b[start:end], cv2.IMREAD_GRAYSCALE) for start, end in zip(o, o[1:])]
