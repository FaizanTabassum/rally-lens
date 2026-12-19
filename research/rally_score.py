"""Score visually marked play intervals separately from navy contacts and shot families."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def overlap(left, right):
    common = min(left[1],right[1])-max(left[0],right[0])
    total = max(left[1],right[1])-min(left[0],right[0])
    return max(0.,common)/total if total>0 else 0.


def pairs(scores, cutoff):
    if not len(scores) or not len(scores[0]):
        return []
    scores = np.array(scores)
    # Prioritize number of eligible pairs and then total overlap.
    eligible = scores>=cutoff
    i,j = linear_sum_assignment(eligible*(len(scores)+1+scores), maximize=True)
    return [(int(a),int(b)) for a,b in zip(i,j) if eligible[a,b]]


def evaluate(data, marks):
    actual = marks['rallies']
    pred = [(r['start'],r['end']) for r in data['rallies'] if r['likely']]
    matches = pairs([[overlap(a,b) for b in pred] for a in actual], .5)
    report = dict(marked=len(actual),proposed=len(pred),matched=len(matches),pairs=matches)
    if 'contacts' in marks:
        truth = marks['contacts']
        report['contacts'] = len(truth)
        for mode in ('previous','linked'):
            candidates = [e for e in data['turns'] if (e['prior'] and not e['warning'])] if mode=='previous' else [
                e for e in data['turns'] if e['status'] in ('linked','recovered','serve check')]
            ids = pairs([[1-abs(t-e['t']) if g==e['group'] else -1 for e in candidates]
                         for t,g,_ in truth],.85)
            result = [dict(time=truth[i][0],group=truth[i][1],expected=truth[i][2],
                           predicted=candidates[j]['shot'],detected=candidates[j]['t']) for i,j in ids]
            typed = [r for r in result if r['expected'] not in ('Hit','Overhead')]
            report[mode] = dict(proposed=len(candidates),matched=len(ids),typed=sum(
                r['predicted']==r['expected'] for r in typed),matches=result)
        report['family_marks'] = sum(k not in ('Hit','Overhead') for _,_,k in truth)
    return report
