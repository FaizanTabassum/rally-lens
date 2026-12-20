"""Review a silent doubles clip from the fixed, left-facing match 10 camera."""
import argparse
from pathlib import Path

import joblib
import numpy as np

from research import doubles_transfer as dt, match_contacts as mc
from research.red_model import save
from research.vision_scan import Tracker, scan as scan_video


def vision(scan):
    return mc.features(scan, None, fusion=False, intro_seconds=0)


def train_visual(folder):
    """Fit without audio, colour candidates or whole-frame movement."""
    _, scans = mc.load(folder, mc.DEV)
    refs = {n: mc.marks(folder, n) for n in mc.DEV}
    clips = {n: vision(scans[n]) for n in mc.DEV}
    extra = {n: dt.add_context(d, scans[n]['cuts']) for n, d in clips.items()}
    choice = dt.select_exchanges(dt.crossfit(clips, extra, refs), refs)
    return dict(models=dt.train(mc.DEV, clips, extra, refs), selection=choice,
                shot=mc.train_strokes(folder, extra), clips=mc.DEV, review_only=True)


class OneCourt(Tracker):
    """Suppress the moving background beyond the left post in this view."""
    cache_tag = 'match10-left-278x204-v1'

    def predict(self, images):
        stack = np.stack(images)
        patch = stack[:, :204, :278]
        patch[:] = np.median(patch[::5], axis=0).astype('uint8')
        return super().predict(stack)


def align(scan):
    if scan['fps'] != 30 or scan['native'] != 60 or scan['width'] != 640:
        raise ValueError('Expected the 16:9 match 10 export at 60 fps')
    # Mirror the near side and shift net height into the development view.
    peaks = scan['peaks'].copy()
    peaks[:, 0] = 628 - peaks[:, 0]
    peaks[:, 1] += 30
    return dict(scan, peaks=peaks)


def infer(scan, profile):
    d = vision(align(scan))
    extra = dt.add_context(d, scan['cuts'])
    proposals = dt.predictions(profile['models'], d, extra)
    return dt.classify(proposals, profile['selection'], profile['shot'], extra)


def review(film, profile, dest):
    if dest.suffix != '.json':
        raise ValueError('Choose a JSON review output')
    cache = dest.with_suffix('.match10.npz')
    scan_video(film, cache, tracker=OneCourt())
    with np.load(cache) as data:
        events = infer(data, profile)
        save(dest, dict(source=data['source'].item(), review_only=True, events=events))
    return events


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('film', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--model', type=Path, default=Path('data/phase16/visual.joblib'))
    args = parser.parse_args()
    review(args.film, joblib.load(args.model), args.dest)
