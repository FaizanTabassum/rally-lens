"""Store extracted landmarks without video frames and compare event rules offline."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import numpy as np
from events import consolidate, detect, rally_events
from review import count_audit


def save_tracks(path, poses, track, fps, offset):
    points = np.full((len(poses),33,3),np.nan,dtype=np.float32)
    shuttle = np.full((len(poses),2),np.nan,dtype=np.float32)
    for i,pose in enumerate(poses):
        if pose is not None:
            points[i] = pose
    for i,xy in track.items():
        shuttle[i] = xy
    np.savez_compressed(path,poses=points,shuttle=shuttle,fps=fps,offset=offset)


def load_tracks(path):
    with np.load(path,allow_pickle=False) as data:
        points, shuttle = data['poses'], data['shuttle']
        fps, offset = float(data['fps']), float(data['offset'])
    if (points.shape != (len(points),33,3) or shuttle.shape != (len(points),2)
            or not np.isfinite([fps,offset]).all() or fps <= 0):
        raise ValueError('Invalid tracking arrays or time base')
    return ([q if np.isfinite(q).all() else None for q in points],
            {i:tuple(xy) for i,xy in enumerate(shuttle) if np.isfinite(xy).all()},
            fps,offset)


def main():
    from replay import contact_candidates, find_candidates
    from predict import stroke_at
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tracks',type=Path)
    parser.add_argument('labels',type=Path)
    parser.add_argument('--counts',type=Path)
    args = parser.parse_args()
    windows = []
    if args.counts:
        with args.counts.open(encoding='utf-8-sig') as f:
            windows = list(csv.DictReader(f))
    poses,track,fps,offset = load_tracks(args.tracks)
    with args.labels.open(encoding='utf-8-sig') as f:
        labels = list(csv.DictReader(f))
    if not labels or any(not offset<=float(r['match_seconds'])<offset+len(poses)/fps for r in labels):
        parser.error('Expected labels for this clip only. Check the match offset.')
    contacts = contact_candidates(poses,track,fps)
    base = detect(poses,track,fps,contacts,stroke_at)
    proposed = rally_events(poses,track,fps,contacts,stroke_at,find_candidates(poses,fps))
    for name,events in [('strict',base),('proposed',proposed),('counted',consolidate(proposed,fps))]:
        intervals,rows = count_audit(labels,windows,events,fps,offset)
        if intervals:
            print(name, 'start, end, expected, detected', intervals)
        print(name,Counter((r['review'],r['predicted']) for r in rows))


if __name__ == '__main__':
    main()
