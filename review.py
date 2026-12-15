"""Compare detector events to reviewed windows. Each row and prediction is used once."""
import csv
from collections import Counter


def compare(rows, events, fps, offset=0, tolerance=.4):
    """Match closest times first, independently of class or prior detector output."""
    times = [float(row['match_seconds']) for row in rows]
    stamps = [offset+e.frame/fps for e in events]
    pairs = sorted((abs(t-u),i,j) for i,t in enumerate(times)
                   for j,u in enumerate(stamps) if abs(t-u)<=tolerance+1e-8)
    matched, used = {}, set()
    for _,i,j in pairs:
        if i not in matched and j not in used:
            matched[i] = j
            used.add(j)
    result = []
    for i,row in enumerate(rows):
        j = matched.get(i)
        predicted = events[j].kind.capitalize() if j is not None else 'None'
        label = row['review'].strip()
        if label in ('Unsure','Duplicate',''):
            status = 'Skip'
        elif predicted == 'Review':
            status = 'Deferred'
        elif predicted == label or (label == 'No hit' and predicted == 'None'):
            status = 'Match'
        elif predicted == 'None':
            status = 'Miss'
        else:
            status = 'Conflict'
        result.append(dict(match_seconds=times[i],review=label,predicted=predicted,
                           detector_seconds=round(stamps[j],3) if j is not None else '',
                           status=status))
    for j,e in enumerate(events):
        if j not in used:
            result.append(dict(match_seconds=round(stamps[j],3),review='',predicted=e.kind.capitalize(),
                               detector_seconds=round(stamps[j],3),status='Unreviewed'))
    return sorted(result,key=lambda r:r['match_seconds'])


def audit(path, output, events, fps, offset):
    with open(path, encoding='utf-8-sig', newline='') as f:
        rows = compare(list(csv.DictReader(f)),events,fps,offset)
    if not rows:
        raise ValueError('Empty review')
    print(Counter((r['review'],r['predicted']) for r in rows))
    with open(output,'w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def count_audit(labels, windows, events, fps, offset):
    """Replace overlapping hit labels with independent clip counts for evaluation."""
    remaining = list(labels)
    report = []
    previous = -float('inf')
    for w in sorted(windows,key=lambda r:float(r['start_seconds'])):
        start,end = float(w['start_seconds']),float(w['end_seconds'])
        if not previous <= start < end:
            raise ValueError('Invalid or overlapping contact intervals')
        previous = end
        answer = w['near_contacts'].strip()
        remaining = [r for r in remaining if not
                     (r['review']=='Hit' and start<=float(r['match_seconds'])<end)]
        n = sum(e.kind=='hit' and start<=offset+e.frame/fps<end for e in events)
        expected = {'0 hits':0,'1 hit':1,'2 hits':2}.get(answer)
        report.append((start,end,expected,n))
    outside = [e for e in events if e.kind!='hit' or not any(
        a<=offset+e.frame/fps<b for a,b,_,_ in report)]
    return report,compare(remaining,outside,fps,offset)
