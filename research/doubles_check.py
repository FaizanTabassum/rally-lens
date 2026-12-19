"""Compare saved doubles output with sparse private spot checks and match contacts."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from research.doubles_tracks import SLOTS
from research.rally_score import pairs


def spot_checks(data, checks):
    details = {}
    for r in data['rallies']:
        if r['id'] not in checks:
            continue
        k, *refs = checks[r['id']]
        frame = r['positions'][k]
        errors = [None]*4
        for slots in [(0, 1), (2, 3)]:
            have = [i for i in slots if SLOTS[i] in frame]
            anonymous = data['profile'] == 'personal' and slots[0] == 2
            scores = [[1 - np.linalg.norm(np.subtract(refs[i], frame[SLOTS[j]]['foot'])) / 20
                       if anonymous or i == j else -1 for j in have] for i in slots]
            for i, j in pairs(scores, 0):
                errors[slots[i]] = round(float((1-scores[i][j])*20), 1)
        details[r['id']] = dict(frame=k, found=len(frame), errors_px=errors)
    return dict(marked=4*len(details), reported=sum(q['found'] for q in details.values()),
                within_20px=sum(x is not None for q in details.values() for x in q['errors_px']),
                details=details)


def contact_checks(data, marks):
    hz = data['hz']
    events = [e for r in data['rallies'] for e in r['events']]
    scores = [[1-abs(float(m['seconds'])-e['time_s']) if e['side'] == m['side'] else -1
               for e in events] for m in marks]
    result = dict(marked=len(marks), proposed=len(events), time_side_matches=len(pairs(scores, .85)))
    for side in ('near', 'far'):
        times = [float(m['seconds']) for m in marks if m['side'] == side]
        sampled = observed = 0
        for t in times:
            for r in data['rallies']:
                k = round((t-r['start'])*hz)
                if 0 <= k < len(r['positions']) and abs(t-r['start']-k/hz) <= .10:
                    sampled += 1
                    observed += int(r['formations'][side][k] is not None)
                    break
        result[side] = dict(marked=len(times), sampled=sampled, pair_observed=observed)
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('data'))
    root = ap.parse_args().root
    out = root/'phase13'
    checks = json.loads((out/'checks.json').read_text())
    result = {}
    for profile in ('personal', 'match'):
        data = json.loads((out/(profile+'.json')).read_text())
        result[profile] = spot_checks(data, checks)
    with (root/'phase5/test-marks.csv').open(newline='') as f:
        result['contacts'] = contact_checks(data, list(csv.DictReader(f)))
    (out/'evaluation.json').write_text(json.dumps(result, indent=2))
    print(result)
