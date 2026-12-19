"""Doubles formation and shot-choice review, computed independently per rally."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from research.court_tracking import calibrate
from research.doubles_scan import windows, HZ, court_background
from research.doubles_tracks import track
from research.red_evaluate import sources

SIDES = ('far', 'near')
FORMATIONS = ('side by side', 'front and back', 'staggered', 'close')
# This camera is fixed for the tournament excerpt. Feet and court are at 960 x 540.
MATCH_POINTS = [[0, 0, 10, 329], [0, 6.7, 44, 392], [6.1, 6.7, 526, 334],
                [0, 8.68, 69, 438], [.46, 8.68, 137, 428], [3.05, 8.68, 419, 384],
                [3.05, 4.72, 278, 341], [3.05, 12.64, 785, 497]]


def formation(xy):
    """Geometry only. A formation alone does not establish tactical intent."""
    if len(xy) != 2 or not np.isfinite(xy).all():
        return None
    dx, dy = abs(np.subtract(*xy))
    if np.hypot(dx, dy) < 1.35:
        return 'close'
    if dx >= 1.35 and dx > 1.3*dy:
        return 'side by side'
    if dy >= 1.35 and dy > 1.3*dx:
        return 'front and back'
    return 'staggered'


def pair(frame, side):
    slots = [side+'1', side+'2']
    if not all(key in frame for key in slots):
        return None
    xy = np.stack([frame[key]['xy'] for key in slots])
    shape = formation(xy)
    if shape is None:
        return None
    x = xy[:, 0]
    # Largest unoccupied lateral interval between player centres and the sidelines.
    gaps = [x.min(), np.ptp(x), 6.1-x.max()]
    j = int(np.argmax(gaps))
    lane = ('left', 'middle', 'right')[j] if gaps[j] >= 2.7 else None
    front = int(np.argmin(abs(xy[:, 1]-6.7))) + 1 if shape == 'front and back' else None
    return dict(shape=shape, front=front, lane=lane, width=round(float(np.ptp(x)), 2),
                spacing=round(float(np.linalg.norm(xy[0]-xy[1])), 2))


def changes(states):
    """Require three samples in each shape. Never infer a change across missing data."""
    output = []
    current = candidate = None
    count = 0
    last = -1
    for i, state in enumerate(states):
        if not state:
            current = candidate = None
            count = 0
            continue
        if state['shape'] not in FORMATIONS[:2]:
            candidate = None
            count = 0
            continue
        label = (state['shape'], state['front'])
        if label != candidate:
            count = 0
            candidate = label
        count += 1
        if count < 3:
            continue
        if current and current != label and i-2-last <= 4:
            output.append(dict(frame=i-2, before=current[0], after=label[0],
                               front_swap=current[0] == label[0]))
        current = label
        last = i
    return output


def at_contact(states, k):
    """Use a local consensus. Never extrapolate past an unseen player."""
    if not 0 <= k < len(states) or states[k] is None:
        return None
    group = [s for s in states[max(0, k-1):k+2] if s]
    result = states[k].copy()
    for field in ('shape', 'lane', 'front'):
        if sum(s[field] == result[field] for s in group) < 2:
            result[field] = None
    if result['shape'] != 'front and back':
        result['front'] = None
    return result


def shared_reach(frames, k, point):
    """Flag both racket-side wrists approaching a single measured contact for review."""
    if point is None or not 0 <= k < len(frames):
        return False
    for frame in frames[max(0, k-1):k+1]:
        if 'far1' not in frame or 'far2' not in frame:
            continue
        players = [frame['far1'], frame['far2']]
        if any(d['pose'] is None or d['pose'][16, 2] < .55 for d in players):
            continue
        wrists = [d['pose'][16, :2] for d in players]
        if (wrists[0][0]-point[0])*(wrists[1][0]-point[0]) >= 0:
            continue
        # The apparent shoulder-to-hip scale shrinks sharply in a lunge.
        # Require each arm to extend toward the contact, not just a nearby wrist.
        def reaching(wrist, d):
            radius = max(28, d['scale'])
            toward = point - d['center']
            advance = (wrist-d['center']) @ toward / max(1., np.linalg.norm(toward))
            return (np.linalg.norm(wrist-point) < 2.5*radius and advance > .40*radius
                    and abs(wrist[0]-d['center'][0]) > .3*radius)
        if all(reaching(wrist, d) for wrist, d in zip(wrists, players)):
            return True
    return False


def choice(shot, opposition, contest):
    if shot.lower() not in ('lift', 'clear', 'smash', 'drive', 'push', 'drop', 'net shot', 'net kill'):
        return None
    if contest:
        return 'Check both rackets. Call the middle early and leave the next lane to your partner.'
    if not opposition or not opposition['shape']:
        return None
    lane = opposition['lane']
    if not lane:
        return None
    if shot.lower() in ('lift', 'clear'):
        return 'If you have time and height, compare a flat return with a deep shot toward the '+lane+'.'
    if lane == 'middle':
        return 'If the shuttle is high enough, compare a shot between the defenders with the straight option.'
    return 'Check whether a controlled placement to the '+lane+' was available at contact.'


def clock(seconds):
    m, cs = divmod(round(seconds*100), 6000)
    return f'{m:02d}:{cs/100:05.2f}'


def shuttle_points(root, r):
    folder = sources(root, r['clip'], r['clip'] == 'closing')[1]
    with (folder/'shuttle.csv').open(newline='') as f:
        return {round(float(v['seconds']), 5): np.array([float(v['x_px']), float(v['y_px'])])*1.5
                for v in csv.DictReader(f) if v['status'] == 'observed' and v['x_px']}


def analyze(r, frames, profile, points):
    sides = {side: [pair(f, side) for f in frames] for side in SIDES}
    rotations = []
    for side, states in sides.items():
        for change in changes(states):
            rotations.append(dict(side=side, time_s=round(r['start']+change['frame']/HZ, 3), **change))
    events = []
    for e in r['sequence']:
        t = e['time_s']
        k = round((t-r['start'])*HZ)
        if (not r['start'] <= t <= r['end'] or not 0 <= k < len(frames)
                or abs(r['start']+k/HZ-t) > .10):
            k = None
        side = e.get('side', 'far')
        other = 'near' if side == 'far' else 'far'
        us = at_contact(sides[side], k) if k is not None else None
        them = at_contact(sides[other], k) if k is not None else None
        contest = profile == 'personal' and k is not None and shared_reach(frames, k, points.get(round(t, 5)))
        cue = choice(e['shot'], them, contest) if profile == 'personal' else None
        events.append(dict(time_s=t, clock=clock(t), frame=k, shot=e['shot'], side=side, team=us,
                           opposition=them, shared_reach=contest, cue=cue))
    positions = [{key: dict(foot=d['foot'].round(1).tolist(), xy=d['xy'].round(2).tolist(),
                            pose_supported=d['pose'] is not None) for key, d in f.items()} for f in frames]
    return dict(id=r['id'], start=r['start'], end=r['end'], positions=positions,
                formations=sides, rotations=rotations, events=events)


def summarize(rallies):
    result = dict(rallies=len(rallies), frames=sum(len(r['positions']) for r in rallies),
                  all_four=sum(len(f) == 4 for r in rallies for f in r['positions']))
    for side in SIDES:
        counts = Counter(d['shape'] for r in rallies for d in r['formations'][side] if d)
        changes_seen = [x for r in rallies for x in r['rotations'] if x['side'] == side]
        result[side] = dict(observed=sum(counts.values()), shapes=dict(counts),
                            transitions=len(changes_seen), swaps=sum(d['front_swap'] for d in changes_seen))
    return result


def report(root, profile):
    if profile == 'personal':
        cfg = json.loads((root/'phase3/court.json').read_text())
    else:
        cfg = dict(video='match', reference_size=[960, 540], floor_xy_m_to_image_xy_px=MATCH_POINTS)
    matrix, rms = calibrate(cfg, cfg['video'])
    rallies = []
    background = court_background(root, root/'phase13/scans')[0] if profile == 'match' else None
    for r in windows(root, profile):
        frames = track(root, profile, r, matrix, background)
        points = shuttle_points(root, r) if profile == 'personal' else {}
        rallies.append(analyze(r, frames, profile, points))
    return dict(profile=profile, hz=HZ, calibration_rms_px=round(rms, 2),
                summary=summarize(rallies), rallies=rallies)


def export(data, folder):
    folder.mkdir(exist_ok=True, parents=True)
    name = data['profile']
    (folder/(name+'.json')).write_text(json.dumps(data, allow_nan=False))
    with (folder/(name+'-shots.csv')).open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['rally', 'clock', 'seconds', 'side', 'shot', 'pair_shape', 'opposing_shape',
                         'opposing_lane', 'shared_reach_review', 'practice_option'])
        for r in data['rallies']:
            for e in r['events']:
                other = e['opposition'] or {}
                writer.writerow([r['id'], e['clock'], e['time_s'], e['side'], e['shot'],
                                 (e['team'] or {}).get('shape'), other.get('shape'), other.get('lane'),
                                 e['shared_reach'], e['cue']])

    with (folder/(name+'-rallies.csv')).open('w', newline='') as f:
        writer = csv.writer(f)
        fields = ['rally', 'start', 'end', 'sampled_frames', 'all_four', 'shots']
        stats = ['paired_frames', *FORMATIONS, 'transitions']
        writer.writerow(fields + [side+'_'+key.replace(' ', '_') for side in SIDES for key in stats]
                        + ['shared_reach_times'])
        for r in data['rallies']:
            s = summarize([r])
            shots = ' | '.join(e['clock']+' '+e['side']+' '+e['shot'] for e in r['events'])
            row = [r['id'], clock(r['start']), clock(r['end']), s['frames'], s['all_four'], shots]
            for side in SIDES:
                transitions = [clock(v['time_s'])+' '+v['before']+' to '+v['after']
                               if not v['front_swap'] else clock(v['time_s'])+' front player changed'
                               for v in r['rotations'] if v['side'] == side]
                row.append(s[side]['observed'])
                row.extend(s[side]['shapes'].get(key, 0) for key in FORMATIONS)
                row.append(' | '.join(transitions))
            row.append(' | '.join(e['clock'] for e in r['events'] if e['shared_reach']))
            writer.writerow(row)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('data'))
    ap.add_argument('--profile', choices=('personal', 'match'), required=True)
    args = ap.parse_args()
    data = report(args.root, args.profile)
    export(data, args.root/'phase13')
    print(data['summary'])
