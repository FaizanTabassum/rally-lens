"""Automatic coaching on calibrated far-court observations. Keep scoring separate."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from research import court_transfer, red_flight
from research.biomechanics import mechanics, pose_window, narrowing, wrist_support
from research.court_tracking import calibrate, transform
from research.far_contacts import inputs
from research.flight import identity
from research.rally_segments import analyze
from research.red_evaluate import read, sources, validate
from research.red_model import save
from research.session_coach import measure, position, summary


def decision(event, rally, corroborated=False):
    """The detector score ranks contacts. It is not a calibrated probability."""
    f = event['flight']
    if not rally or not rally['likely']:
        return 'weak rally evidence'
    if event['overlap'] or event['out_of_reach'] or not event['observed'] or f['shoe_support'] < .65:
        return 'player uncertain'
    close_return = (corroborated and event['shot'] != 'Serve' and f['arrival'] >= 50
                    and f['duration'] >= .2 and f['impulse'] > 200)
    if not np.isfinite(event['score']) or event['score'] < (.5 if close_return else .60):
        return 'weak contact'
    if event['shot'] in ('Uncertain', 'Hit', 'Overhead', ''):
        return 'unresolved shot'
    if f['duration'] < .10 and (f['speed'] < 400 or f['arrival'] < 35):
        return 'short flight'
    if red_flight.trajectory(f)[0] != event['shot']:
        return 'shot needs review'
    return None


def possible_winner(event, rally, path, hz, cuts, matrix):
    """Review hint only. Require terminal descent on the opponent's side."""
    k, end = event['frame'], rally['last']
    stop = end + round(.6*hz)
    if not .2*hz <= end-k <= 1.25*hz or stop >= len(path):
        return False
    if any(k < c <= stop for c in cuts) or any(i > k + .12*hz for i in rally['turns']):
        return False
    tail = path[end-6:end+1]
    if not np.isfinite(tail).all() or tail[-1, 1] - tail[0, 1] < 20:
        return False
    # A small final bounce is allowed only with later stationary observations.
    if (np.min(np.diff(tail[:-1, 1])) < -3 or tail[-1, 1] < tail[-2, 1] - 10
            or np.max(np.linalg.norm(np.diff(tail, axis=0), axis=1)) > 45):
        return False
    x, y = transform([tail[-1]*1.5], matrix)[0]
    if not .1 < x < 6 or not 6.9 < y < 13.3:
        return False
    post = path[end+1:stop+1]
    post = post[np.isfinite(post).all(1)]
    return bool(len(post) >= 4 and np.max(np.linalg.norm(post-tail[-1], axis=1)) < 25
                and np.max(np.ptp(post[-4:], axis=0)) < 6)


def assign(events, rallies, hz, cuts, supported=()):
    """Match each contact to at most one flight segment, respecting cuts."""
    grouped = {r['id']: [] for r in rallies}
    review = []
    for e in events:
        k = e['frame']
        candidates = [r for r in rallies if r['first']-.16*hz <= k <= r['last']+.12*hz
                      and not any(min(k, r['first']) < c <= max(k, r['last']) for c in cuts)]
        rally = min(candidates, key=lambda r: max(0, r['first']-k, k-r['last']), default=None)
        reason = decision(e, rally, k in supported)
        if reason:
            review.append(dict(clip=e['clip'], time_s=e['t'], shot=e['shot'],
                               score=e['score'], reason=reason))
        if rally:
            grouped[rally['id']].append((e, reason))
    return grouped, review


def clip_report(movie, source, cfg, events, model, digest, cache, hand):
    work, folder, poses = source
    name = folder.name
    track_path = work / 'red' / (name + '.npz')
    meta, track, path, _, _ = inputs(folder, track_path)
    with np.load(folder / 'scan.npz') as scan:
        times, cuts = scan['times'], scan['cuts']
        hz = meta['sample_rate']
        expected = meta['start'] + np.arange(len(track))/hz
        if (scan['source'].item() != identity(movie) or len(times) != len(expected)
                or not np.allclose(times, expected, rtol=0, atol=.001)):
            raise ValueError('Mismatched recording or clock for ' + name)
    for e in events:
        k = e['frame']
        if (e['clip'] != name or not 0 <= k < len(times) or abs(times[k]-e['t']) > .001):
            raise ValueError('Mismatched event clock')
    matrix, _ = calibrate(cfg, movie.name)
    intervals = analyze(folder, poses, cfg)['rallies']
    def pose(k):
        return pose_window(movie, meta, track, cuts, k, model, digest, cache / f'{name}-{k}.npz')
    supported = {e['frame'] for e in events if e['score'] < .60 and e['shot'] != 'Serve'
                 and wrist_support(pose(e['frame'])[0], path[e['frame']], hand)}
    grouped, review = assign(events, intervals, hz, cuts, supported)
    good = (track[:, 9] == 1) & (track[:, 7] > .11)
    spread = np.where(track[:, 2] >= 12, track[:, 2], np.nan)
    samples = np.column_stack((times, track[:, 4], track[:, 6], spread))[good]
    boundaries = np.r_[times[0], times[cuts], times[-1]+1/hz]
    rows, rallies = [], []
    for r in intervals:
        if not r['likely']:
            continue
        sequence = grouped[r['id']]
        rally_id = f"{name}-{r['id']}"
        rally = dict(id=rally_id, clip=name, start=r['start'], end=r['end'],
                     sequence=[], possible_winner_s=None)
        rallies.append(rally)
        for i, (e, reason) in enumerate(sequence):
            if reason:
                continue
            k, t = e['frame'], e['t']
            j = np.searchsorted(boundaries, t, side='right')
            a, b = boundaries[j-1:j+1]
            if i:
                a = max(a, sequence[i-1][0]['t'] + .001)
            follow, interval = None, None
            if i + 1 < len(sequence):
                nxt, uncertain = sequence[i+1]
                b = min(b, nxt['t'])
                if not uncertain and nxt['shot'] != 'Serve' and .25 < nxt['t']-t <= 2:
                    follow, interval = nxt['shot'], round(nxt['t'] - t, 2)
            elif possible_winner(e, r, path, hz, cuts, matrix):
                rally['possible_winner_s'] = t
            near = good & (abs(times-t) <= .101) & (times >= a) & (times < b)
            zone = None if e['jump'] else position(track[near], matrix)
            image, world = pose(k)
            body = mechanics(image, world, path[k], hand, e['jump'])
            row = dict(clip=name, rally=rally_id, frame=k, time_s=t, shot=e['shot'],
                       score=e['score'], zone=zone, next_shot=follow, interval_s=interval,
                       narrowing_s=None if e['jump'] else narrowing(samples, t, b),
                       wrist_supported=k in supported,
                       **measure(samples, t, a, b), **body)
            rows.append(row)
            rally['sequence'].append(dict(time_s=t, shot=e['shot']))
    return dict(contacts=rows, rallies=rallies, review=review)


METRICS = ('elbow_deg', 'left_knee_bend_deg', 'right_knee_bend_deg',
           'shoulder_turn_deg', 'hip_offset', 'contact_above_shoulder', 'half_return_s', 'narrowing_s')


def combine(clips):
    records = sorted((r for clip in clips for r in clip['contacts']), key=lambda r: r['time_s'])
    result = summary(records)
    result['rallies'] = sorted((r for clip in clips for r in clip['rallies']), key=lambda r: r['start'])
    result['review'] = sorted((e for clip in clips for e in clip['review']), key=lambda e: e['time_s'])
    result['coverage'] = {k: sum(r[k] is not None for r in records) for k in METRICS}
    paired = [r for r in records if r['narrowing_s'] is not None and r['half_return_s'] is not None]
    if paired:
        result['drills'].append(dict(focus='Recover after the reach', times=[r['time_s'] for r in paired],
            cue='Compare when the feet draw closer with when the torso starts coming back. '
                'Have a partner alternate a repeat feed and a change of direction. '
                'Count how many of 10 second shuttles you reach in balance.'))
    result['review_reasons'] = dict(Counter(e['reason'] for e in result['review']))
    result['by_shot'] = {}
    for shot in result['shots']:
        group = [r for r in records if r['shot'] == shot]
        stats = {}
        for metric in METRICS:
            values = [r[metric] for r in group if r[metric] is not None]
            if len(values) >= 3:
                stats[metric] = dict(n=len(values), median=round(float(np.median(values)), 2))
        if stats:
            result['by_shot'][shot] = stats
    return result

def clock(t):
    minutes, cs = divmod(round(t*100), 6000)
    return f'{minutes:02d}:{cs/100:05.2f}'


def export(report, dest):
    dest.mkdir(parents=True, exist_ok=True)
    save(dest / 'session.json', report)
    columns = ('clip', 'rally', 'clock', 'time_s', 'shot', 'score', 'zone', 'foot_span',
               'travel', 'status', *METRICS, 'wrist_supported', 'next_shot', 'interval_s')
    with (dest / 'automatic.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        for r in report['contacts']:
            writer.writerow(dict(r, clock=clock(r['time_s'])))
    notes = ['# RallyLens · Automatic session', '',
             f"{report['count']} contacts used for coaching. {len(report['review'])} held for review.",
             f"{len(report['rallies'])} likely rallies. Sequences show this player only.", '',
             '## Shot mix', '', ', '.join(f'{n} {shot}' for shot, n in report['shots'].items()) or 'No supported contacts.',
             '', '## Practice', '']
    for drill in report['drills']:
        notes += ['**' + drill['focus'] + '**', '', drill['cue'], '',
                  'Watch ' + ', '.join(map(clock, drill['times'][:4])) + '.', '']
    notes += ['## Movement estimates', '',
              'Angles are estimates from a single camera. Values below are medians for at least three observations.',
              'Knee bend starts at zero for a straight leg. Elbow angle approaches 180° as the arm straightens.',
              'Shoulder turn estimates the change in shoulder direction around contact.', '',
              '| Shot | Elbow | Left knee bend | Right knee bend | Shoulder turn |',
              '|---|---|---|---|---|']
    for shot, group in report['by_shot'].items():
        angles = [f"{group[k]['median']:.0f}° ({group[k]['n']})" if k in group else '—'
                  for k in METRICS[:4]]
        notes.append('| ' + ' | '.join([shot, *angles]) + ' |')
    notes += ['', '## Footwork and recovery', '',
              'Foot time measures a sustained 30% reduction in visible shoe spacing after a wide reach. '
              'Torso time measures a sustained halfway return toward the earlier horizontal position. '
              'Both start at contact and depend on camera angle. A blank means the motion could not be confirmed.',
              '', '| Source | Shot | Foot time | Torso time |', '|---|---|---|---|']
    for row in report['contacts']:
        times = [row['narrowing_s'], row['half_return_s']]
        if any(t is not None for t in times):
            cells = [f'{t:.2f} s' if t is not None else '—' for t in times]
            notes.append(f"| {clock(row['time_s'])} | {row['shot']} | {cells[0]} | {cells[1]} |")
    notes += ['', '## Exchanges', '', 'The time range bounds the detected flight. Check possible finishes on video.', '']
    for r in report['rallies']:
        if r['sequence']:
            text = ' → '.join(e['shot'] for e in r['sequence'])
            tag = ' · possible finish, verify' if r['possible_winner_s'] is not None else ''
            notes.append(f"- {clock(r['start'])}–{clock(r['end'])}  {text}{tag}")
    notes += ['', '## Needs review', '']
    for e in report['review']:
        notes.append(f"- {clock(e['time_s'])}  {e['shot']} · {e['reason']}")
    (dest / 'Session.md').write_text('\n'.join(notes) + '\n')


def predict_group(movie, root, names, model, base, config, test):
    """Automatic path reads observations and fitted parameters only."""
    if model['source'] != identity(movie) or config['video'] != movie.name:
        raise ValueError('Calibration or model belongs to another source')
    output = {}
    for name in names:
        if not name.isidentifier():
            raise ValueError('Invalid cache name')
        work, folder, poses = sources(root, name, test)
        data = court_transfer.extract(work, folder, config, poses, movie, base)
        output[name] = court_transfer.infer(data, model, base, root/'phase4/fit', model['shared'])
    return output


def run_reports(movie, root, calls, test_names, task, hand, dest):
    from research.verify_windows import detector
    config = read(root / 'phase3/court.json')
    digest = hashlib.sha256(task.read_bytes()).hexdigest()
    cv2.setNumThreads(1)
    reports = {}
    with detector(task) as model:
        for name, events in calls.items():
            source = sources(root, name, name in test_names)
            reports[name] = clip_report(movie, source, config, events, model, digest, dest/'pose', hand)
    return reports


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('movie', type=Path)
    ap.add_argument('--task', required=True, type=Path)
    ap.add_argument('--hand', required=True, choices=('left', 'right'))
    ap.add_argument('--root', type=Path, default=Path('data'))
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--clips', nargs='+', required=True)
    ap.add_argument('--closing', action='store_true', help='Use the separate held-out observation directory')
    args = ap.parse_args()
    model = read(args.root/'phase7/fit/personal.json')
    base = read(args.root/'strokes/current.json')
    config = read(args.root/'phase3/court.json')
    calls = predict_group(args.movie, args.root, args.clips, model, base, config, args.closing)
    checks = {}
    for name in calls:
        work = sources(args.root, name, args.closing)[0]
        with np.load(work/'red'/(name+'.npz')) as z:
            checks[name] = float(z['start']), float(z['start'] + z['seconds'])
    validate(checks)
    reports = run_reports(args.movie, args.root, calls, calls if args.closing else set(),
                          args.task, args.hand, args.output)
    export(dict(basis='automatic', hand=args.hand, **combine(list(reports.values()))), args.output)


if __name__ == '__main__':
    main()
