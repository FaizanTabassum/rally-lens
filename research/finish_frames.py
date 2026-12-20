"""Source-clock frames for overlap tracking and end-of-flight review."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from research.flight import identity
from research.vision_scan import frames

FPS = 30


def yellow(image):
    # Include stationary observations, which the moving-flight scan normally excludes.
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (21, 52, 137), (48, 255, 255))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    for n in range(1, count):
        x, y, width, height, area = stats[n]
        if not 3 <= area <= 290 or max(width, height) > 33 or area < .20*width*height:
            continue
        patch = hsv[y:y+height, x:x+width][labels[y:y+height, x:x+width] == n]
        yield (*centers[n], width, height, area, *np.median(patch, axis=0))


def load(path):
    return json.loads(path.read_text())


def cache(movie, folder, r, source):
    key = json.dumps([source, r['start'], r['end'], FPS, 960, 540, 1.2])
    target = folder/(r['id']+'.npz')
    if target.exists():
        with np.load(target) as z:
            if z['key'].item() == key:
                return
    images, colors, jumps = [], [], []
    prior = None
    for i, im in enumerate(frames(movie, r['start'], r['end']-r['start']+1.2, FPS, 960, height=540)):
        images.append(cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 91])[1])
        small = cv2.resize(im, (96, 54), interpolation=cv2.INTER_AREA)
        if prior is not None and cv2.absdiff(small, prior).mean() > 22:
            jumps.append(i)
        prior = small
        if i/FPS >= r['end']-r['start']-1.85:
            colors.extend((i, *row) for row in yellow(im))
    if not images:
        raise ValueError('Empty recording window')
    temp = target.with_suffix('.tmp.npz')
    np.savez(temp, key=key, images=np.concatenate(images),
             offsets=np.cumsum([0]+list(map(len, images))), cuts=np.array(jumps, int),
             yellow=np.array(colors, 'f').reshape(-1, 9))
    temp.replace(target)
    print(r['id'], len(images), flush=True)


def collect(root, movie, profile):
    source = identity(movie)
    base = root/'phase13'
    data = load(base/(profile+'.json'))
    out = root/'phase14/frames'
    out.mkdir(parents=True, exist_ok=True)
    for r in data['rallies']:
        with np.load(base/'scans'/(r['id']+'.npz')) as archive:
            key = json.loads(archive['key'].item())
            if key[0] != source or key[2:6] != [r['start'], r['end'], profile, data['hz']]:
                raise ValueError('Wrong recording or changed time window')
        cache(movie, out, r, source)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('movie', type=Path)
    ap.add_argument('--profile', choices=('personal', 'match'), required=True)
    ap.add_argument('--root', type=Path, default=Path('data'))
    args = ap.parse_args()
    cv2.setNumThreads(1)
    collect(args.root, args.movie, args.profile)
