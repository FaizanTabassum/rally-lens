"""Refit, then evaluate overlap tracking and rally endings on the two fixed views."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from research.court_tracking import calibrate
from research.doubles_check import contact_checks, spot_checks
from research.doubles_scan import HZ, windows
from research.doubles_tactics import (MATCH_POINTS, SIDES, at_contact, changes, clock, export,
                                      pair, summarize)
from research.doubles_view import draw_maps
from research.finish_frames import collect, load
from research.flight import identity
from research.landing import estimate, outcome, path_samples
from research.overlap_flow import track_window


def refit(root, personal, match, task):
    from research.coach_benchmark import run
    from research.doubles_transfer import run as train_match
    from research.transfer_fit import train_shared
    out = root/'phase14'
    out.mkdir(parents=True, exist_ok=True)
    model = train_shared(root, match)
    (out/'shared.json').write_text(json.dumps(model, allow_nan=False, separators=(',', ':')))
    train_match(root/'phase5', out)
    run(personal, root, task, 'right', out, model)


def verify(r, source, hz):
    if (r['id'],r['start'],r['end'],hz) != (source['id'],source['start'],source['end'],HZ):
        raise ValueError('Changed tracking clock. Regenerate the doubles observations.')
    def signature(e):
        return e['time_s'], e['shot'], e.get('side','far')
    if list(map(signature,r['events'])) != list(map(signature,source['sequence'])):
        raise ValueError('Changed contacts. Regenerate the doubles observations.')


def update(r, positions, fixes):
    r.update(positions=positions, fixes=fixes, rotations=[])
    for side in SIDES:
        states = [pair(frame,side) for frame in positions]
        r['formations'][side] = states
        for v in changes(states):
            stamp = round(r['start'] + v['frame']/HZ, 3)
            r['rotations'].append(dict(side=side, time_s=stamp, **v))
    for e in r['events']:
        k = e['frame']
        if k is None:
            continue
        side = e['side']
        other = 'near' if side=='far' else 'far'
        e['team'] = at_contact(r['formations'][side],k)
        e['opposition'] = at_contact(r['formations'][other],k)
        # A recovered position alone should not create a new placement cue.
        e['estimated_slots'] = [s for s,v in positions[k].items() if 'method' in v]


def analyze(root, profile):
    personal = profile == 'personal'
    out = root/'phase14'
    data = load(root/'phase13'/(profile+'.json'))
    base = data['summary']
    cfg = load(root/'phase3/court.json') if personal else dict(
        video='match', reference_size=[960,540], floor_xy_m_to_image_xy_px=MATCH_POINTS)
    matrix, _ = calibrate(cfg,cfg['video'])
    for r, source in zip(data['rallies'], windows(root, profile, out), strict=True):
        verify(r, source, data['hz'])
        path = path_samples(root,source['clip'] if personal else 'match')
        with np.load(out/'frames'/(r['id']+'.npz')) as scan:
            positions, fixes = track_window(r,scan,matrix,personal)
            update(r,positions,fixes)
            landing = estimate(r,path,matrix,scan['yellow'],scan['cuts'])
        team, reason = outcome(landing,r['events'][-1],path)
        r.update(landing=landing, likely_winner=team, reason=reason)
    rallies = data['rallies']
    stats = summarize(rallies)
    stats['sources'] = dict(Counter(p.get('method','base') for r in rallies
                                    for frame in r['positions'] for p in frame.values()))
    stats['landings'] = dict(Counter((r['landing'] or {}).get('bounds','unknown') for r in rallies))
    stats['outcomes'] = dict(Counter(r['likely_winner'] or 'review' for r in rallies))
    data.update(summary=stats, baseline=base)
    return data


def write(data, out):
    export(data, out)
    name = data['profile']
    with (out/(name+'-endings.csv')).open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['rally','start','last_detected_shot','shot_time','estimated_impact',
                         'floor_x_m','floor_y_m','landing_side','bounds','settled_samples',
                         'likely_winner','reason','flow_positions','overlap_reassignments'])
        for r in data['rallies']:
            item = r['landing'] or {}
            last = r['events'][-1]
            counts = Counter(p.get('method') for frame in r['positions'] for p in frame.values())
            writer.writerow([r['id'],clock(r['start']),last['shot'],last['clock'],
                             clock(item['time_s']) if item else '',*(item.get('court_m') or ['','']),
                             item.get('side'),item.get('bounds','unknown'),item.get('settled_samples'),
                             r['likely_winner'] or 'review',r['reason'],counts['two-way flow'],
                             counts['partner reassigned']])
    draw_maps(data).save(out/(name+'-court.png'))


def run(root, personal, match, task=None):
    path_samples.cache_clear()
    if task is not None:
        refit(root, personal, match, task)
    out = root/'phase14'
    checks = root/'phase13/checks.json'
    report = {}
    for profile, movie in [('personal', personal), ('match', match)]:
        collect(root, movie, profile)
        data = analyze(root,profile)
        data['recording'] = identity(movie)
        write(data, out)
        report[profile] = dict(before=data['baseline'],after=data['summary'])
        if checks.exists():
            report[profile]['spot_check'] = spot_checks(data,load(checks))
        if profile=='match':
            with (root/'phase5/test-marks.csv').open(newline='') as f:
                marks = list(csv.DictReader(f))
            report['match']['contacts'] = contact_checks(data, marks)
        print(profile,data['summary'],flush=True)
    (out/'evaluation.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('personal',type=Path)
    ap.add_argument('match',type=Path)
    ap.add_argument('--root',type=Path,default=Path('data'))
    ap.add_argument('--refit',metavar='POSE_TASK',type=Path,
                    help='Refit split-specific models and refresh the contact evaluations first')
    args = ap.parse_args()
    cv2.setNumThreads(1)
    run(args.root,args.personal,args.match,args.refit)
