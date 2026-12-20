"""Local coaching from reviewed far-court contacts or cached portrait detections."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from research.court_tracking import calibrate, transform, zone
from research.flight import identity
from research.red_track import smooth


def measure(samples, time, start, end):
    """Observed [seconds, stabilized torso x, torso scale, visible horizontal foot span].

    Only compare within this player's continuous segment. The half-return is
    movement along the image x axis, not running speed or tactical readiness.
    """
    dt = samples[:, 0] - time
    ok = ((samples[:, 0] >= start) & (samples[:, 0] < end)
          & np.isfinite(samples[:, :3]).all(axis=1) & (samples[:, 2] > 0)
          & (dt >= -.81) & (dt <= 1.21))
    dt = dt[ok]
    x, scale, span = samples[ok, 1:].T
    result = dict(foot_span=None, travel=None, half_return_s=None, status='insufficient track')
    hit = abs(dt) <= .101
    setup = dt <= -.59
    if hit.sum() < 2 or not np.any(abs(dt) <= .061):
        return result
    paired = hit & np.isfinite(span) & (span > 0)
    if paired.sum() >= 2:
        result['foot_span'] = round(float(np.median(span[paired] / scale[paired])), 2)
    if setup.sum() < 2 or dt[0] > -.68:
        return result
    # Do not use interpolation, sudden jumps or a track reacquired after a gap.
    gaps = np.diff(dt)
    jumps = abs(np.diff(x)) > (.65 + 6 * gaps) * np.minimum(scale[1:], scale[:-1])
    breaks = np.flatnonzero((gaps > .17) | jumps | (gaps <= 0))
    stop = breaks[0] + 1 if len(breaks) else len(dt)
    if dt[stop-1] < 0 or stop <= np.flatnonzero(hit)[-1]:
        return result
    origin, contact = np.median(x[setup]), np.median(x[hit])
    delta = contact - origin
    travel = abs(delta) / np.median(scale[hit])
    result['travel'] = round(float(travel), 2)
    if travel < .8:
        return dict(result, status='small shift')
    since = None
    for t, pos in zip(dt[:stop], x[:stop]):
        if t < .05:
            continue
        if (pos - origin) / delta <= .5:
            if since is None:
                since = t
            if t - since >= .095:
                return dict(result, status='crossed', half_return_s=round(float(since), 2))
        else:
            since = None
    return dict(result, status='no crossing in window' if dt[stop-1] >= 1.15 else 'short window')


def position(feet, matrix):
    """Estimate standing zone only when multiple frames show two separated shoes."""
    feet = feet[feet[:, 2] >= 12]
    if len(feet) < 3 or np.ptp(feet[:, 1]) > 6:
        return None
    # A red upper lies slightly above the floor. Withhold depth near a line
    # when plausible sole offsets disagree on the zone.
    p = np.median(feet[:, :2], axis=0)
    xy = transform(p + [[0, 2], [0, 6]], matrix)
    if not np.isfinite(xy).all() or (xy < 0).any() or (xy > [6.1, 6.7]).any():
        return None
    depths = {zone(x, y).split()[-1] for x, y in xy}
    return depths.pop() if len(depths) == 1 else None


def personal_track(root, movie, name):
    paths = ('phase4/raw', 'phase3/benchmark', 'phase3/replay', 'phase12/replay')
    scan = next(root / d / name / 'scan.npz' for d in paths if (root / d / name / 'scan.npz').exists())
    with np.load(root / 'phase4/red' / (name + '.npz')) as z, np.load(scan) as s:
        hz, times, cuts = float(z['hz']), s['times'], s['cuts']
        raw = z['raw']
        expected = float(z['start']) + np.arange(len(raw)) / hz
        if (identity(movie) != z['source'].item() or identity(movie) != s['source'].item()
                or len(times) != len(raw) or not np.allclose(times, expected, rtol=0, atol=.001)):
            raise ValueError('Footage or clock mismatch for ' + name)
        track = smooth(raw, hz, cuts)
    valid = (track[:, 9] == 1) & (track[:, 7] > .11)
    bounds = np.r_[times[0], times[cuts], times[-1] + 1 / hz]
    return times[valid], track[valid], bounds


def personal(root, movie):
    config = json.loads((root / 'phase3/court.json').read_text())
    matrix, error = calibrate(config, movie.name)
    groups = defaultdict(list)
    with (root / 'phase7/all-contacts.csv').open(newline='') as file:
        for r in csv.DictReader(file):
            if r['visual'] and r['visual'] != 'Unmatched':
                groups[r['clip']].append((float(r['source_s']), r['visual']))
    rows = []
    for name, contacts in groups.items():
        times, track, bounds = personal_track(root, movie, name)
        span = np.where(track[:, 2] >= 12, track[:, 2], np.nan)
        samples = np.column_stack((times, track[:, 4], track[:, 6], span))
        section = []
        for t, shot in sorted(contacts):
            j = np.searchsorted(bounds, t, side='right')
            if not 0 < j < len(bounds):
                raise ValueError('Mark outside ' + name)
            a, b = bounds[j-1:j+1]
            mask = (abs(times - t) <= .101) & (times >= a) & (times < b)
            section.append(dict(clip=name, segment=int(j), time_s=t, shot=shot,
                                zone=position(track[mask], matrix)))
        assess(section, samples, bounds)
        rows.extend(section)
    rows.sort(key=lambda r: r['time_s'])
    return dict(source=movie.name, basis='reviewed', calibration_rms_px=round(error, 2),
                **summary(rows))


def assess(rows, samples, bounds):
    for i, row in enumerate(rows):
        t, j = row['time_s'], row['segment']
        a, b = bounds[j-1:j+1]
        row.update(next_shot=None, interval_s=None)
        if i and rows[i-1]['time_s'] >= a:
            a = rows[i-1]['time_s'] + .001
        if i + 1 < len(rows) and rows[i+1]['time_s'] < b:
            nxt = rows[i+1]
            b = nxt['time_s']
            if b - t < .25:
                raise ValueError('Duplicate or unordered player contacts')
            if b - t <= 2 and 'serve' not in nxt['shot'].lower():
                row.update(next_shot=nxt['shot'], interval_s=round(b-t, 2))
        row.update(measure(samples, t, a, b))


def summary(rows):
    shots = Counter(r['shot'] for r in rows)
    returns = [r['half_return_s'] for r in rows if r['status'] == 'crossed']
    quick = [r for r in rows if r['interval_s'] is not None and r['shot'].lower() == 'smash']
    serves = [r for r in rows if r['interval_s'] is not None and 'serve' in r['shot'].lower()]
    drills = []
    if quick:
        drills.append(dict(focus='Smash and follow up', times=[r['time_s'] for r in quick],
            follow_ups=dict(Counter(r['next_shot'] for r in quick)),
            cue='After each smash, bring the racket in front and watch the defender. '
                'Have a partner mix a block and a flat return for 2 sets of 6. Count controlled second shots.'))
    if serves:
        drills.append(dict(focus='Serve and read the return', times=[r['time_s'] for r in serves],
            follow_ups=dict(Counter(r['next_shot'] for r in serves)),
            cue='Serve 10 times against mixed returns. Keep the racket up for a loose net reply '
                'and call the deeper return with your partner. Count clean first responses.'))
    lifts = [r for r in rows if r['shot'].lower() == 'lift']
    if len(lifts) >= 2:
        drills.append(dict(focus='Lift or drive', times=[r['time_s'] for r in lifts],
            cue='Ask for 10 mixed feeds. Try a deep lift from below the tape and a flat drive '
                'when you meet the shuttle early with a clear lane. Count how often you hit your target.'))
    # Rank only comparable shots in the same view. A wide projected stance
    # can be deliberate and is a prompt for reviewing video, never a fault.
    visible = [r for r in lifts if r['foot_span'] is not None]
    if len(visible) >= 5:
        widest = sorted(visible, key=lambda r: r['foot_span'], reverse=True)[:2]
        drills.append(dict(focus='Footwork on wide lifts', times=[r['time_s'] for r in widest],
            visible_lifts=len(visible), median_span=float(np.median([r['foot_span'] for r in visible])),
            cue='Compare the two widest visible stances on lifts. Alternate 6 feeds to each side. '
                'Push back toward your coverage area and check if you can change direction on the next feed.'))
    depth = defaultdict(Counter)
    for r in rows:
        if r['zone']:
            depth[r['shot']][r['zone']] += 1
    return dict(count=len(rows), shots=dict(shots.most_common()),
                depth_by_shot={shot: dict(counts) for shot, counts in depth.items()},
                movement=dict(Counter(r['status'] for r in rows)),
                median_crossing_s=round(float(np.median(returns)), 2) if len(returns) >= 3 else None,
                drills=drills, contacts=rows)


def portrait(events, tracks, length):
    """Keep IDs local to one recording. Reject isolated and unassigned contacts."""
    from research.portrait_tracks import SLOTS
    automatic = [e for e in events if not e['review']]
    grouped = defaultdict(list)
    skipped = Counter()
    for e in events:
        player, k = e['player'], e['frame']
        if e['review']:
            skipped['review'] += 1
        elif player not in SLOTS or e['side'] != ('near' if player.startswith('N') else 'far'):
            skipped['unassigned'] += 1
        elif not any(other['side'] != e['side'] and 5 <= abs(k - other['frame']) <= 72
                     for other in automatic):
            skipped['isolated'] += 1
        else:
            grouped[player].append(dict(segment=1, time_s=k / 30, shot=e['shot'], zone=None))
    players = {}
    for player, rows in grouped.items():
        observed = []
        for k, frame in sorted(tracks.items()):
            if player not in frame:
                continue
            d = frame[player]
            ankles = d['pose'][27:29]
            span = abs(ankles[0, 0] - ankles[1, 0]) if ankles[:, 2].min() >= .65 else np.nan
            observed.append([k / 30, d['stable'][0], d['scale'], span])
        rows.sort(key=lambda r: r['time_s'])
        assess(rows, np.asarray(observed).reshape(-1, 4), [0, length / 30])
        players[player] = summary(rows)
    return dict(basis='automatic', skipped=dict(skipped), players=players)


def cached_portrait(root, movie):
    from hashlib import sha256
    import joblib
    from research.portrait_fusion import analyze

    folder = root / 'phase9'
    name = movie.stem
    with (np.load(root / 'phase8/motion' / (name + '.npz')) as m,
          np.load(folder / 'scans' / (name + '.npz')) as s,
          np.load(folder / 'scans' / (name + '-dense.npz')) as z):
        motion, scan, dense = dict(m), dict(s), dict(z)
    key, proposals = json.loads(dense['key'].item())
    digest, net, near, step, _ = json.loads(scan['key'].item())
    if (key != scan['key'].item() or digest != motion['sha'].item()
            or digest != sha256(movie.read_bytes()).hexdigest() or step != int(scan['step'])):
        raise ValueError('Stale portrait observations')
    package = joblib.load(folder / 'portrait.joblib')
    events, tracks, _, _ = analyze(motion, scan, net, near, package, dense)
    if proposals != [[e['frame'], e['side']] for e in events]:
        raise ValueError('Refresh the dense scan with the current model')
    return dict(source=movie.name, **portrait(events, tracks, len(motion['offsets'])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', choices=['personal', 'portrait'])
    parser.add_argument('movie', type=Path)
    parser.add_argument('--root', type=Path, default=Path('data'))
    parser.add_argument('--csv', type=Path, help='Optional per-contact coaching log')
    args = parser.parse_args()
    run = personal if args.profile == 'personal' else cached_portrait
    result = run(args.root, args.movie)
    if args.csv:
        groups = result['players'] if args.profile == 'portrait' else {'personal': result}
        columns = ('player', 'clip', 'clock', 'time_s', 'shot', 'zone', 'foot_span', 'travel',
                   'status', 'half_return_s', 'next_shot', 'interval_s')
        with args.csv.open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=columns, extrasaction='ignore')
            writer.writeheader()
            for player, data in groups.items():
                for row in data['contacts']:
                    minutes, cs = divmod(round(row['time_s'] * 100), 6000)
                    writer.writerow({'player': player, 'clip': args.movie.stem, **row,
                                     'clock': f'{minutes:02d}:{cs/100:05.2f}'})
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
