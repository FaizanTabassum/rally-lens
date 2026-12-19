"""Refit with disjoint time blocks, then score automatic coaching against saved marks."""
import argparse
from pathlib import Path
import numpy as np

from research import rally_score, red_flight, court_transfer
from research.automatic_coach import combine, export, run_reports
from research.flight import identity
from research.red_evaluate import read, sources, validate
from research.red_model import save
from research.red_review import compare, aggregate
from research.transfer_evaluate import assemble, check_refs


def blocks(spans, intervals):
    validate(spans)
    validate(dict(enumerate(intervals)))
    groups = [[n for n, (s, e) in spans.items() if a <= s and e <= b] for a, b in intervals]
    if len(groups) < 2 or not all(groups) or sorted(sum(groups, [])) != sorted(spans):
        raise ValueError('Every development clip needs exactly one withheld block')
    return groups


def score(refs, calls):
    counts = aggregate([compare(calls[n], ref) for n, ref in refs.items()])
    n = counts['correct']
    counts['correct_per_call'] = n/counts['proposed'] if counts['proposed'] else None
    counts['correct_per_mark'] = n/counts['marked'] if counts['marked'] else None
    return counts


def evaluate(root, calls, reports, dev, test):
    coached = {n: [dict(t=e['time_s'], shot=e['shot']) for e in clip['contacts']]
               for n, clip in reports.items()}
    result = {}
    for split, refs in [('development', dev), ('held', test)]:
        result[split] = dict(raw=score(refs, calls), coached=score(refs, coached))
    marks = {
        'personal': read(root/'phase3/independent-marks.json')['personal'],
        'final': read(root/'phase3/final-marks.json'),
        'doubles': read(root/'phase3/doubles-manual.json'),
    }
    rallies = {}
    for name, ref in marks.items():
        pred = [(r['start'], r['end']) for r in reports[name]['rallies']]
        pairs = rally_score.pairs([[rally_score.overlap(a, b) for b in pred] for a in ref['rallies']], .5)
        rallies[name] = dict(marked=len(ref['rallies']), proposed=len(pred), matched=len(pairs))
    result['rallies'] = rallies
    return result


def run(movie, root, task, hand, dest, shared):
    check_refs(root/'phase6')
    dev, test = read(root/'phase6/development.json'), read(root/'phase6/test.json')
    profile = read(root/'phase6/fit/flight.json')
    config = read(root/'phase3/court.json')
    base = read(root/'strokes/current.json')
    spans = profile['intervals']
    held = read(root/'phase6/evaluation.json')['intervals']
    if (profile['source'] != identity(movie) or config['video'] != movie.name or
            set(dev) != set(spans) or set(test) != set(held) or set(dev) & set(test)):
        raise ValueError('Unexpected source or split')
    validate({**spans, **held})
    for name, span in {**spans, **held}.items():
        work = sources(root, name, name in test)[0]
        with np.load(work/'red'/(name+'.npz')) as z:
            observed = [z['start'], z['start'] + z['seconds']]
            if z['source'].item() != identity(movie) or not np.allclose(observed, span, rtol=0, atol=.001):
                raise ValueError('Mismatched source or split for ' + name)
    groups = blocks(spans, read(root/'phase6/block-check.json')['blocks'])
    data = assemble(root, movie, base, config, dev, False)
    other = assemble(root, movie, base, config, test, True)
    calls = {}
    for group in groups + [list(test)]:
        training = {n: labels for n, labels in dev.items() if n not in group}
        model = red_flight.train(data, training)
        if set(model['clips']) & set(group):
            raise ValueError('Overlap in personal fit')
        for name in group:
            rows = (data if name in data else other)[name]
            calls[name] = court_transfer.infer(rows, model, base, root/'phase4/fit', shared)
    dest.mkdir(parents=True, exist_ok=True)
    save(dest/'calls.json', calls)
    reports = run_reports(movie, root, calls, test, task, hand, dest)
    for folder, names in [('withheld', dev), ('held', test)]:
        report = combine([reports[n] for n in names])
        export(dict(basis='automatic', hand=hand, **report), dest/folder)
    scores = evaluate(root, calls, reports, dev, test)
    save(dest/'scores.json', scores)
    print(scores)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('movie', type=Path)
    ap.add_argument('--task', required=True, type=Path)
    ap.add_argument('--hand', required=True, choices=('left', 'right'))
    ap.add_argument('--root', type=Path, default=Path('data'))
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--shared', type=Path)
    args = ap.parse_args()
    run(args.movie, args.root, args.task, args.hand, args.output,
        read(args.shared or args.root/'phase7/fit/shared.json'))
