"""Track yellow shuttle flights in fixed-camera practice videos, in 360p coordinates."""
from bisect import bisect_left
from itertools import groupby
from math import hypot

import cv2
import numpy as np


def spots(frame):
    # Fast moving yellow shuttles lose saturation in motion blur.
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (23, 30, 138), (48, 255, 255))
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if 3 <= w * h <= 520 and max(w, h) < 41:
            patch = mask[y:y+h, x:x+w]
            if cv2.countNonZero(patch) >= 3:
                yield x + w / 2, y + h / 2, w, h, cv2.minMaxLoc(hsv[y:y+h, x:x+w, 1], mask=patch)[1]


def identity(path):
    stat = path.stat()
    return f'{stat.st_size}:{stat.st_mtime_ns}'


def trajectories(points, fps, *, min_distance=25):
    """Link points by direction and speed, allowing short gaps and drag."""

    if not len(points):
        return
    t, x, y, w, h, saturation = points.T
    # Ignore background objects repeated in the same small region.
    valid = (saturation >= 44) & (w * h >= 6)
    points = points[valid]
    if not len(points):
        return
    t, x, y = points[:, :3].T
    tiles = ((t // (2*fps) * 64 + y // 6) * 512 + x // 6).astype(np.int64)
    _, idx, count = np.unique(tiles, return_inverse=True, return_counts=True)
    moving = points[count[idx] < max(8, .36*fps)]
    active = []
    gap_limit = max(2, round(.06 * fps))
    def accepted(line):
        a, b = line[0], line[-1]
        return (len(line) >= max(5, round(.1 * fps)) and
                hypot(b[1]-a[1], b[2]-a[2]) >= min_distance and len(line) >= .45*(b[0]-a[0]))
    for frame, group in groupby(moving, key=lambda p: int(p[0])):
        options = [(frame, float(x), float(y)) for _, x, y, *_ in group]
        keep = []
        for line in sorted(active, key=len, reverse=True):
            last, x, y = line[-1]
            dt = frame - last
            if dt > gap_limit:
                if accepted(line):
                    yield line
                continue
            keep.append(line)
            if not options:
                continue
            if len(line) == 1:
                tolerance = 2700 * dt / fps
            else:
                k, u, v = line[max(0, len(line)-3)]
                vx, vy = (x-u)/(last-k), (y-v)/(last-k)
                speed = hypot(vx, vy)
                drag = max(.6, 1 - speed * .006)
                x, y = x + vx * dt * drag, y + vy * dt * drag
                tolerance = 2.8 + (.75 + speed * .25) * dt
            dist, i = min((hypot(a-x, b-y), j) for j, (_, a, b) in enumerate(options))
            if dist <= tolerance:
                line.append(options.pop(i))
        active = keep + [[p] for p in options]
    yield from filter(accepted, active)


def turns(lines, fps):
    """Pair approaching and departing arcs. A sudden acceleration can be a glancing hit."""

    lines = sorted(lines, key=lambda line: line[0][0])
    starts = [line[0][0] for line in lines]
    proposals = []
    for incoming in lines:
        frame, x, y = incoming[-1]
        k, ax, ay = incoming[-min(len(incoming), max(4, round(.10*fps)))]
        dx, dy = x-ax, y-ay
        if hypot(dx, dy) < 6:
            continue
        for j in range(bisect_left(starts, frame), len(lines)):
            outgoing = lines[j]
            gap = (starts[j]-frame)/fps
            if gap > .095:
                break
            start, u, v = outgoing[0]
            end, bx, by = outgoing[min(len(outgoing)-1, max(4, round(.105*fps)))]
            ux, uy = bx-u, by-v
            length = hypot(ux, uy)
            if length < 18 or hypot(u-x, v-y) > 24 + gap*3200:
                continue
            # Reject effectively continuous tracks and large sideways jumps.
            cosine = (dx*ux + dy*uy) / (hypot(dx, dy) * length)
            speed = length*fps/(end-start)
            if cosine > .5 and speed < 1.8*hypot(dx, dy)*fps/(frame-k):
                continue
            if abs((u-x)*uy - (v-y)*ux) / length > 16 + gap*220:
                continue
            if ((u-x)*ux + (v-y)*uy) / length < -14:
                continue
            if hypot(bx-x, by-y) < 28:
                continue
            path = np.asarray(outgoing[:min(len(outgoing), max(5,round(.11*fps)+1))])
            if np.linalg.norm(np.diff(path[:, 1:], axis=0), axis=1).sum() > 1.25*length:
                continue
            slope = (by-y) / hypot(bx-x, by-y)
            proposal = dict(frame=frame, x=x, y=y, dy=by-y, slope=round(slope, 3),
                            pixels_per_second=round(speed), incoming=incoming, outgoing=outgoing)
            proposals.append((speed*(1.4-cosine)/(1+gap), proposal))
    kept = []
    for _, row in sorted(proposals, key=lambda pair: -pair[0]):
        if all(abs(row['frame']-other['frame']) > .22*fps for other in kept):
            kept.append(row)
    return sorted(kept, key=lambda row: row['frame'])


def classify_turn(event, poses, center, rate, model, *, sparse=False):
    """Fuse projected flight with pose votes. Returns review hints, never training labels."""
    from predict import pose_windows, logits

    point = np.array([event['x'], event['y']])
    radius = max(1, round(.12*rate))
    reach = []
    for p in poses[max(0, center-radius):center+radius+1]:
        if p is None or p[[11,12,23,24],2].min() < .4:
            continue
        shoulder = p[11:13,:2].mean(0)
        hip = p[23:25,:2].mean(0)
        scale = np.linalg.norm(hip-shoulder)
        if scale < 12:
            continue
        for wrist in p[15:17]:
            if wrist[2] >= .4:
                reach.append((float(np.linalg.norm(wrist[:2]-point)/scale),
                              float((shoulder[1]-point[1])/scale),
                              float((shoulder[1]-wrist[1])/scale), float(scale)))
    if not reach or min(reach)[0] > 1.65:
        return None
    distance, height, wrist, scale = min(reach)
    vectors = pose_windows(poses, center, rate)
    if len(vectors) < 2:
        if not sparse:
            return None
        motion = 'descending' if event['dy'] > .4*scale else 'rising' if event['dy'] < -.4*scale else 'flat'
        return dict(stroke='uncertain', flight=motion, wrist_distance=round(distance,2), wrist_above_shoulder=round(wrist,2),
                    timing_votes=0, windows=len(vectors), contact_above_shoulder=round(height,2),
                    pose='unavailable', pose_score=0., alternatives={})
    x = np.stack(vectors)[:,:288].reshape(-1,24,12).transpose(0,2,1)
    scores = logits(model, x)
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    p = (exp / exp.sum(axis=1, keepdims=True)).mean(0)
    prob = dict(zip(model['labels'], p))
    top = max(prob, key=prob.get)
    label = 'uncertain'
    dy = event['dy']/scale
    slope = event['slope']
    speed = event['pixels_per_second']/scale
    motion = 'descending' if dy > .4 else 'rising' if dy < -.4 else 'flat'
    if height > .45 and wrist > 0:
        # Only suggest a smash when an elevated, fast descending exit and the
        # pose distribution agree on an overhead. Perspective cannot give km/h.
        overhead = sum(prob[k] for k in ('smash','drop','clear'))
        if slope > .32 and dy > 1 and speed > 12 and overhead > .6 and prob['smash'] > .1:
            label = 'possible smash'
        elif dy < -.5 and top == 'clear' and prob[top] >= .55:
            label = 'possible clear'
        elif top == 'drop' and prob[top] >= .6 and motion == 'descending':
            label = 'possible drop'
        else:
            label = 'overhead'
    elif height < -.25 and motion == 'rising':
        if top.endswith('serve') and prob[top] >= .5:
            label = 'possible ' + top
        elif top == 'lift' and prob[top] >= .6:
            label = 'possible lift'
    elif top not in ('smash','drop','clear','lift') and not top.endswith('serve') and prob[top] >= .7:
        label = 'possible ' + top
    return dict(stroke=label, flight=motion, wrist_distance=round(distance,2), wrist_above_shoulder=round(wrist,2),
                timing_votes=int((scores.argmax(1)==p.argmax()).sum()), windows=len(scores),
                contact_above_shoulder=round(height,2), pose=top, pose_score=round(float(prob[top]),3),
                alternatives={k:round(float(prob[k]),3) for k in sorted(prob,key=prob.get,reverse=True)[:3]})
