"""Pose estimates around automatic contacts. Reject obscured joints independently."""
import hashlib
import json
import numpy as np

from research.far_contacts import locate
from research.flight import identity
from research.vision_scan import frames

# The original frames are 1920 by 1080. Pose and shuttle use the 640 by 360 map.
OFFSETS = np.arange(-9, 7)


def pose_window(movie, meta, track, cuts, k, model, task_hash, cache):
    hz = meta['sample_rate']
    key = json.dumps([identity(movie), meta['start'], hz, k, task_hash, OFFSETS.tolist(),
                      hashlib.sha256(track.tobytes()).hexdigest(), list(map(int, cuts))])
    if cache.exists():
        with np.load(cache) as z:
            if z['key'].item() == key:
                return z['image'], z['world']
    image = np.full((len(OFFSETS), 33, 3), np.nan)
    world = np.full_like(image, np.nan)
    start = max(0, k + int(OFFSETS[0]))
    end = min(len(track), k + int(OFFSETS[-1]) + 1)
    for i, frame in enumerate(frames(movie, meta['start'] + start/hz, (end-start)/hz,
                                     hz, 1920, height=1080), start):
        if i >= end or track[i, 9] != 1 or track[i, 7] <= .11:
            continue
        if any(min(k, i) < c <= max(k, i) for c in cuts):
            continue
        pair = locate(frame, track[i], model, world=True)
        if pair is None:
            continue
        p, xyz = pair
        center = p[[11, 12, 23, 24], :2].mean(0) * 1.5
        if np.linalg.norm(center - track[i, 4:6]) > .55 * track[i, 6]:
            continue
        slot = i - k - OFFSETS[0]
        image[slot], world[slot] = p, xyz
    cache.parent.mkdir(parents=True, exist_ok=True)
    temp = cache.with_suffix('.pending.npz')
    np.savez_compressed(temp, image=image, world=world, key=key)
    temp.replace(cache)
    return image, world

def angle(a, b, c):
    """Included angle at b, in degrees."""
    u, v = a-b, c-b
    scale = np.linalg.norm(u) * np.linalg.norm(v)
    if not np.isfinite(scale) or scale < 1e-6:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(u @ v / scale, -1, 1))))


def median_at_hit(values, tolerance):
    values = np.asarray(values)
    use = (abs(OFFSETS) <= 2) & np.isfinite(values)
    if use.sum() < 3 or not (use & (abs(OFFSETS) <= 1)).any():
        return None
    center = np.median(values[use])
    if np.median(abs(values[use] - center)) > tolerance:
        return None
    return round(float(center), 2)


def wrist_support(image, shuttle, hand):
    """Corroborate a marginal return with observed racket-side wrist proximity."""
    wrist = image[:, 16 if hand == 'right' else 15]
    scale = np.linalg.norm(image[:, 11:13, :2].mean(1) - image[:, 23:25, :2].mean(1), axis=1)
    use = (abs(OFFSETS) <= 3) & (wrist[:, 2] >= .65) & (scale > 8)
    if use.sum() < 3 or not np.isfinite(shuttle).all():
        return False
    distances = np.linalg.norm(wrist[use, :2] - shuttle, axis=1)/scale[use]
    return bool(distances.min() <= 1.3 and np.median(distances) <= 1.8)


def narrowing(samples, t, end):
    """Time to a sustained 30% reduction in visible foot spread after a wide reach."""
    dt = samples[:, 0] - t
    valid = ((dt >= -.10) & (dt <= 1.20) & (samples[:, 0] < end)
             & np.isfinite(samples[:, 3]) & (samples[:, 2] > 0))
    widths = samples[valid, 3] / samples[valid, 2]
    dt = dt[valid]
    hit = abs(dt) <= .10
    if hit.sum() < 3 or not np.any(abs(dt) <= .045):
        return None
    reference = np.median(widths[hit])
    if reference < 1.2:
        return None
    since = None
    for i in range(1, len(dt)):
        if dt[i] - dt[i-1] > .11:
            return None
        if dt[i] < .10 or widths[i] > .7*reference:
            since = None
        elif since is None:
            since = dt[i]
        elif dt[i] - since >= .095:
            return round(float(since), 2)
    return None


def shoulder_turn(xyz, visible):
    """Apparent shoulder yaw change between preparation and follow-through."""
    axis = xyz[:, 12] - xyz[:, 11]
    length = np.hypot(axis[:, 0], axis[:, 2])
    valid = visible & (length > .18) & (length < .65)
    a, b = valid & (OFFSETS <= -5), valid & (OFFSETS >= 2)
    idx = np.flatnonzero(valid)
    if min(a.sum(), b.sum()) < 3 or np.diff(idx).max() > 3:
        return None
    yaw = np.degrees(np.unwrap(np.arctan2(axis[idx, 2], axis[idx, 0])))
    if np.any(abs(np.diff(yaw)) > 35*np.diff(idx)):
        return None
    first, last = yaw[a[idx]], yaw[b[idx]]
    if max(np.ptp(first), np.ptp(last)) > 45:
        return None
    return round(float(abs(np.median(last) - np.median(first))), 1)


def mechanics(image, world, shuttle, hand, jump):
    """Each metric has its own evidence check. No points are imputed."""
    if hand not in ('left', 'right'):
        raise ValueError('Set the racket hand')
    px = image[:, :, :2]
    def seen(*ids):
        return ((image[:, ids, 2] >= .65).all(1)
                & np.isfinite(image[:, ids]).all((1, 2))
                & np.isfinite(world[:, ids]).all((1, 2)))

    def joint(ids):
        values = [angle(*p[list(ids)]) if ok else np.nan
                  for p, ok in zip(world, seen(*ids), strict=True)]
        return median_at_hit(values, 18)

    arms = (12, 14, 16) if hand == 'right' else (11, 13, 15)
    result = dict(elbow_deg=joint(arms), shoulder_turn_deg=shoulder_turn(world, seen(11, 12, 23, 24)),
                  contact_above_shoulder=None, hip_offset=None)
    for side, ids in [('left', (23, 25, 27)), ('right', (24, 26, 28))]:
        knee = joint(ids)
        result[side + '_knee_bend_deg'] = None if knee is None else round(180 - knee, 1)

    shoulders = px[:, 11:13].mean(1)
    hips = px[:, 23:25].mean(1)
    scale = np.linalg.norm(shoulders - hips, axis=1)
    valid = seen(11, 12, 23, 24) & (scale > 8)
    mid = int(np.flatnonzero(OFFSETS == 0)[0])
    if valid[mid] and np.isfinite(shuttle).all() and np.linalg.norm(
            shuttle - shoulders[mid]) < 3.7*scale[mid]:
        result['contact_above_shoulder'] = round(float(
            (shoulders[mid, 1] - shuttle[1])/scale[mid]), 2)

    # Hip midpoint relative to the visible ankle base is only a 2-D balance cue.
    if not jump:
        ankles = px[:, 27:29, 0]
        width = np.ptp(ankles, axis=1)
        ok = valid & seen(27, 28) & (width > .65*scale)
        offsets = np.full(len(image), np.nan)
        offsets[ok] = abs(hips[ok, 0] - ankles[ok].mean(1))/(width[ok]/2)
        result['hip_offset'] = median_at_hit(offsets, .3)
    return result

