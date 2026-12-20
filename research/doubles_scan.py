"""Local four-player pose observations for the two fixed-view doubles profiles."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

from research.flight import identity
from research.vision_scan import frames


# (left, top, width, height) in each camera's 960 by 540 image.
CROPS = {
    'personal': [(0, 45, 475, 475), (234, 45, 478, 478), (443, 120, 332, 332),
                 (632, 110, 328, 328), (450, 90, 510, 390)],
    'match': [(0, 75, 455, 455), (244, 55, 480, 480), (0, 151, 290, 287),
              (152, 139, 315, 287), (27, 100, 515, 382)],
}
HZ = 6
DETAIL = {
    'personal': [(x, 170, 242, 242) for x in (420, 520, 625, 718)],
    'match': [(x, 180, 204, 204) for x in (0, 65, 125, 180, 240, 300)],
}


def windows(root, profile, run=None):
    if profile == 'personal':
        for part in ('withheld', 'held'):
            data = json.loads(((run or root/'phase12-coach')/part/'session.json').read_text())
            for r in data['rallies']:
                if r['sequence']:
                    yield r
    else:
        events = json.loads(((run or root/'phase7')/'doubles.json').read_text())['events']
        groups = []
        for e in events:
            if not groups or e['seconds'] - groups[-1][-1]['seconds'] > 2.5:
                groups.append([])
            groups[-1].append(e)
        for i, group in enumerate(groups, 1):
            if len(group) >= 3:
                yield dict(id=f'match-{i}', start=group[0]['seconds']-.35,
                           end=min(500., group[-1]['seconds']+1.), sequence=[
                               dict(time_s=e['seconds'], shot=e['hint'], side=e['side'],
                                    score=e['score'], near_score=e['near_score']) for e in group])


def observe(frame, crops, model):
    import mediapipe as mp
    found = []
    for j, (left, top, width, height) in enumerate(crops):
        cut = frame[top:top+height, left:left+width]
        rgb = cv2.cvtColor(cut, cv2.COLOR_BGR2RGB)
        result = model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        for raw in result.pose_landmarks:
            p = np.array([(left + q.x*width, top + q.y*height, q.visibility) for q in raw])
            if p[[11, 12, 23, 24], 2].min() < .55:
                continue
            shoulders = p[11:13, :2].mean(0)
            hips = p[23:25, :2].mean(0)
            scale = np.linalg.norm(shoulders - hips)
            if not 17 <= scale < 110:
                continue
            x, y = np.rint(.62*shoulders + .38*hips).astype(int)
            radius = int(scale*.23)
            if not radius < x < 960-radius or not radius < y < 540-radius:
                continue
            color = np.median(frame[y-radius:y+radius, x-radius:x+radius], axis=(0, 1))
            found.append(np.r_[j, color, p.ravel()])
    return found


def scan(movie, profile, root, task, out):
    from research.verify_windows import detector
    from research.red_evaluate import sources
    src = identity(movie)
    if profile == 'match':
        with np.load(root/'phase5/observations.npz') as z:
            if z['src'].item() != src:
                raise ValueError('Match source changed')
    out.mkdir(parents=True, exist_ok=True)
    task_key = hashlib.sha256(task.read_bytes()).hexdigest()
    with detector(task) as model:
        for r in windows(root, profile):
            if profile == 'personal':
                name = r['clip']
                work = sources(root, name, name == 'closing')[0]
                with np.load(work/'red'/(name+'.npz')) as z:
                    if z['source'].item() != src:
                        raise ValueError('Player track source changed')
            start, end = r['start'], r['end']
            key = json.dumps([src, task_key, start, end, profile, HZ, CROPS[profile]])
            target = out/(r['id']+'.npz')
            if target.exists():
                with np.load(target) as z:
                    if z['key'].item() == key:
                        continue
            rows, views = [], []
            for k, frame in enumerate(frames(movie, start, end-start, HZ, 960, height=540)):
                rows.extend(np.r_[k, row] for row in observe(frame, CROPS[profile], model))
                views.append(cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 86])[1])
            if not views:
                raise ValueError('Empty clip')
            tmp = target.with_suffix('.tmp.npz')
            np.savez_compressed(tmp, key=key, rows=np.asarray(rows, 'f').reshape(-1, 104),
                                images=np.concatenate(views), offsets=np.cumsum([0]+list(map(len, views))))
            tmp.replace(target)
            print(r['id'], len(views), len(rows), flush=True)
    refine(root, profile, task, out)


def refine(root, profile, task, out):
    """A small crop reduces competition from the near players and spectators."""
    import mediapipe as mp
    opts = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(task)),
        num_poses=4, min_pose_detection_confidence=.25, min_pose_presence_confidence=.35)
    with mp.tasks.vision.PoseLandmarker.create_from_options(opts) as model:
        for r in windows(root, profile):
            with np.load(out/(r['id']+'.npz')) as z:
                key = json.dumps([z['key'].item(), DETAIL[profile], .25, .35])
                data, offsets = z['images'], z['offsets']
            target = out/(r['id']+'-detail.npz')
            if target.exists():
                with np.load(target) as z:
                    if z['key'].item() == key:
                        continue
            rows = []
            for k, (a, b) in enumerate(zip(offsets, offsets[1:])):
                frame = cv2.imdecode(data[a:b], cv2.IMREAD_COLOR)
                rows.extend(np.r_[k, row] for row in observe(frame, DETAIL[profile], model))
            tmp = target.with_suffix('.tmp.npz')
            np.savez_compressed(tmp, key=key, rows=np.asarray(rows, 'f').reshape(-1, 104))
            tmp.replace(target)
            print(r['id'], 'detail', len(rows), flush=True)

        if profile == 'match':
            crowd_pass(root, out, model)


def focus(frame, background):
    patch = frame[180:390, :500]
    delta = cv2.absdiff(patch, background).max(axis=-1)
    mask = cv2.morphologyEx((delta > 36).astype('uint8'), cv2.MORPH_CLOSE, np.ones((6, 5), 'uint8'))
    mask = cv2.GaussianBlur(cv2.dilate(mask, np.ones((5, 5), 'uint8')).astype('f'), (9, 9), 0)
    focused = frame.copy()
    alpha = .12+.88*mask[:, :, None]
    focused[180:390, :500] = np.rint(alpha*patch + (1-alpha)*110).astype('uint8')
    return focused


def court_background(root, out):
    """Reference image for separating moving foreground from this static court."""
    samples, sources = [], []
    for r in windows(root, 'match'):
        with np.load(out/(r['id']+'.npz')) as z:
            b, o = z['images'], z['offsets']
            sources.append((r['id'], z['key'].item(), b, o))
            for k in range(0, len(o)-1, 2):
                frame = cv2.imdecode(b[o[k]:o[k+1]], cv2.IMREAD_COLOR)
                samples.append(frame[180:390, :500].copy())
    if not samples:
        return None, []
    return np.median(samples, axis=0).astype('uint8'), sources


def crowd_pass(root, out, model):
    """Suppress repeated spectator pixels in this static tournament excerpt."""
    background, sources = court_background(root, out)
    crops = [(x, 195, 169, 169) for x in range(0, 337, 48)]
    for name, source, data, offsets in sources:
        key = json.dumps([source, hashlib.sha256(background.tobytes()).hexdigest(), crops])
        target = out/(name+'-focus.npz')
        if target.is_file():
            with np.load(target) as z:
                if z['key'].item() == key:
                    continue
        rows = []
        for k, (a, b) in enumerate(zip(offsets, offsets[1:])):
            frame = cv2.imdecode(data[a:b], cv2.IMREAD_COLOR)
            for row in observe(focus(frame, background), crops, model):
                p = row[4:].reshape(33, 3)
                center = .62*p[11:13, :2].mean(0) + .38*p[23:25, :2].mean(0)
                x, y = np.rint(center).astype(int)
                row[1:4] = np.median(frame[y-5:y+6, x-5:x+6], axis=(0, 1))
                rows.append(np.r_[k, row])
        temp = target.with_suffix('.tmp.npz')
        np.savez_compressed(temp, key=key, rows=np.asarray(rows, 'f').reshape(-1, 104))
        temp.replace(target)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('movie', type=Path)
    ap.add_argument('--task', type=Path, required=True)
    ap.add_argument('--root', type=Path, default=Path('data'))
    ap.add_argument('--profile', choices=tuple(CROPS), required=True)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    scan(args.movie, args.profile, args.root, args.task, args.root/'phase13'/'scans')
