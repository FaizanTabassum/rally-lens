"""Offline, player-centred second pass for imported badminton videos."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from research.local_tokens import encode, weights
from research.rackets import Rackets
from research.temporal_probe import phases
from research.vision_scan import Tracker, frames

BASE = 'vjepa2-vitl-256'
STUDENT = 'vjepa2.1-vitl-384'


def crop_box(anchor):
    if not isinstance(anchor, (list, tuple)) or len(anchor) != 3 or not all(
            type(v) in (int, float) and np.isfinite(v) for v in anchor):
        raise ValueError('Invalid player anchor')
    x, y, torso = anchor
    if not (0 <= x <= 1 and 0 <= y <= 1 and .025 <= torso <= .6):
        raise ValueError('Invalid player anchor')
    # Keep the same crop for the entire stroke. A moving crop hides racket speed.
    side = round(360 * np.clip(7 * torso, .40, 1.))
    left = int(np.clip(round(640*x - side/2), 0, 640-side))
    top = int(np.clip(round(360*y - side*.49), 0, 360-side))
    return left, top, side


def window(movie, seconds):
    if not np.isfinite(seconds) or seconds < .5:
        raise ValueError('Missing pre-contact video')
    images = list(frames(movie, seconds-.5, 1., 16, 640))
    if len(images) != 16:
        raise ValueError('Incomplete video window')
    return images


def player_rgb(images, anchor, size):
    x, y, side = crop_box(anchor)
    return np.stack([cv2.cvtColor(cv2.resize(img[y:y+side, x:x+side], (size, size),
                                             interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                     for img in images])


class VideoEncoder:
    def __init__(self, checkpoint, repo=None):
        self.name = STUDENT if repo else BASE
        if repo:
            from research.distilled import DistilledEncoder
            self.encoder = DistilledEncoder(repo, checkpoint)
        else:
            self.net = weights(checkpoint)

    def __call__(self, images, anchor):
        if self.name == STUDENT:
            return self.encoder.temporal(player_rgb(images, anchor, 384))
        result = encode(player_rgb(images, anchor, 256), self.net)
        if result.shape != (8, 1024) or not np.isfinite(result).all():
            raise ValueError('Invalid video tokens')
        return result



def inspect_motion(images, anchor, tracker, rackets):
    """Track shuttle on the whole court and rackets only around the selected player."""
    left, top, side = crop_box(anchor)
    center = np.array([640*anchor[0]-left, 360*anchor[1]-top])
    unit = 360*anchor[2]
    path = tracker.predict(images)
    heads = []
    for i in range(4, 13):
        roi = images[i][top:top+side, left:left+side]
        choices = []
        for d in rackets.detect(roi):
            grip = np.linalg.norm(d['grip'] - center)/unit
            if grip <= 2.25 and .34 <= d['length']/unit <= 2.2:
                choices.append((grip, d))
        choices.sort(key=lambda q:q[0])
        if not choices or (len(choices)>1 and choices[1][0]-choices[0][0]<.5):
            continue
        racket = choices[0][1]
        heads.append([i, *map(float, racket['head']+[left, top]), float(racket['radius'])])
    return dict(shuttle=[[i, float(x), float(y), float(p)] for i,(x,y,p) in enumerate(path)
                         if np.isfinite([x,y,p]).all() and p>=.38], racket=heads)



def changes(tokens):
    # The same wall and court appear throughout a swing. Contrast the phases
    # before fitting, otherwise a new camera can produce one label all game.
    early, strike, finish = np.split(phases(np.asarray(tokens)), 3, axis=1)
    x = np.concatenate([strike-early, finish-strike], axis=1)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def fit_head(tokens, labels, encoder):
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression(C=5, class_weight='balanced', max_iter=500)
    model.fit(changes(tokens), labels)
    if len(model.classes_) < 3:
        raise ValueError('Need at least three shot families')
    return dict(encoder=encoder, labels=model.classes_, weights=model.coef_, bias=model.intercept_)


def video_scores(head, encoder, tokens):
    if str(head['encoder']) != encoder:
        raise ValueError('Train the stroke head with the same video encoder')
    z = head['weights'] @ changes([tokens])[0] + head['bias']
    if not np.isfinite(z).all():
        raise ValueError('Invalid video logits')
    return dict(zip(head['labels'].tolist(), z.tolist()))


def contact(anchor, motion):
    """Locate a turn or an observed racket crossing near this player, never a remote rally."""
    from research.shuttle_path import bends, trajectories_net
    pos = np.array([640*anchor[0], 360*anchor[1]])
    scale = 360*anchor[2]
    path = np.full((16, 3), np.nan)
    for i,x,y,p in motion['shuttle']:
        path[i] = x,y,p
    turns = {b['frame'] for line in trajectories_net(path, 16, [])
             for b in bends(line, 16)}
    choices = []
    for i,x,y,p in motion['shuttle']:
        if abs(i-8)>3 or np.hypot(x-pos[0], y-pos[1]) > 3.35*scale:
            continue
        touch = any(abs(i-k)<=1 and np.hypot(x-u,y-v) <= max(2*r, .56*scale)
                    for k,u,v,r in motion['racket'])
        if not touch and i not in turns:
            continue
        # A direction needs two real observations after contact. A missing
        # shuttle at impact must not create a jump to a static white object.
        after = [(j,a,b) for j,a,b,_ in motion['shuttle'] if i<j<=i+5]
        if len(after)<2 or after[0][0]-i>3:
            continue
        j,a,b = after[0]
        k,u,v = after[1]
        if k-j>2 or (a-x)*(u-a)+(b-y)*(v-b)<=0:
            continue
        dist = np.hypot(u-x,v-y)
        speed = dist*16/(k-i)
        if not 90<=speed<=2400:
            continue
        score = 2*int(touch)+int(i in turns)-.12*abs(i-8)
        choices.append((score,dict(frame=i, racket=touch, turn=i in turns,
                                   height=round(float((pos[1]-y)/scale),2),
                                   slope=round(float((v-y)/dist),2), speed=round(speed))))
    return max(choices, key=lambda pair:pair[0])[1] if choices else None


def family(label):
    label = (label or '').lower()
    return 'serve' if label.endswith('serve') else label


def review(row, motion, scores):
    """Produce a review suggestion. Never replace a confirmed label."""
    pose = family(row.get('pose'))
    best = max(scores, key=scores.get)
    margin = scores[best] - sorted(scores.values())[-2]
    cue = contact(row['anchor'], motion)
    result = dict(video=best, evidence=cue, suggestion=None)
    if not cue:
        # Video and independent arm motion agree. This is still only an overhead.
        if best == 'smash' and row.get('overhead') and margin >= .5:
            result['suggestion'] = 'smash'
        return result
    # Screen direction is meaningful here only from behind the court.
    high = cue['height'] > 1.1
    if high:
        candidates = ('clear', 'drop') if cue['slope']<-.25 else ('smash', 'drop')
        if not row.get('overhead') and not cue['racket']:
            return result
    elif cue['slope']<-.28:
        # A serve and a lift can follow the same arc. Require independent
        # support rather than breaking this tie from trajectory alone.
        if row.get('serveMotion') and cue['height'] < 0 and cue['turn']:
            if best == 'serve' and margin >= .3:
                result['suggestion'] = 'serve'
            return result
        if not cue['racket'] and pose!=best:
            return result
        if best=='serve' or 'serve' in row.get('estimate', ''):
            if best=='serve' and margin>=.3 and 'serve' in row.get('estimate', ''):
                result['suggestion']='serve'
            return result
        candidates = ('lift',)
    else:
        candidates = ('drive','block','push','net shot','net kill')
    votes = {k:scores[k] + .65*(pose==k) for k in candidates if k in scores}
    if not votes:
        return result
    if high:
        if cue['slope']<-.25:
            key = 'clear'
        elif cue['speed']>=300 and cue['slope']>0:
            key = 'smash'
        else:
            key = 'drop'
        if key in votes:
            votes[key] += 1.1
    chosen = max(votes, key=votes.get)
    if chosen=='smash' and (cue['slope']<=0 or cue['speed']<300):
        return result
    if chosen in (pose, best) or (high and chosen==key and row.get('overhead') and chosen!='smash'):
        result['suggestion'] = chosen
    return result



def request_rows(request, movie):
    if (not isinstance(request, dict) or request.get('format')!='rallylens-request-1'
            or type(request.get('match')) is not int or request.get('bytes')!=movie.stat().st_size
            or type(request.get('duration')) not in (int, float)
            or not 0 < request['duration'] < float('inf')):
        raise ValueError('Select the original, unchanged video and its review request')
    cap = cv2.VideoCapture(str(movie))
    try:
        duration = cap.get(cv2.CAP_PROP_FRAME_COUNT)/max(.001, cap.get(cv2.CAP_PROP_FPS))
        if not cap.isOpened() or not 0 < duration < float('inf') or abs(duration-request['duration'])>max(1., .002*duration):
            raise ValueError('Video duration does not match the request')
    finally:
        cap.release()
    rows = request.get('events')
    if not isinstance(rows, list) or not 1<=len(rows)<=5000:
        raise ValueError('Expected 1 to 5000 events')
    previous = -1
    for row in rows:
        if (not isinstance(row, dict) or type(row.get('time')) not in (int, float)
                or not previous < row['time'] <= duration+.5 or row['time']<0):
            raise ValueError('Invalid video timestamps')
        if (type(row.get('overhead')) is not bool or type(row.get('serveMotion', False)) is not bool
                or not isinstance(row.get('estimate'), str)
                or not isinstance(row.get('pose'), (str, type(None)))):
            raise ValueError('Invalid motion evidence')
        crop_box(row.get('anchor'))
        previous = row['time']
    return rows


def analyse(request, movie, encoder, head, tracker, rackets):
    if str(head['encoder']) != encoder.name:
        raise ValueError('Video model and shot classifier do not match')
    rows = request_rows(request, movie)
    events = []
    for i,row in enumerate(rows):
        t = row['time']
        if .5 <= t <= request['duration']-.5:
            images = window(movie, t)
            tokens = encoder(images, row['anchor'])
            scores = video_scores(head, encoder.name, tokens)
            data = inspect_motion(images, row['anchor'], tracker, rackets)
            event = review(row, data, scores)
        else:
            event = dict(suggestion=None, evidence=None, video=None)
        events.append(dict(time=t, **event))
        print(f'{i+1}/{len(rows)}  {t:.2f}s  {event["suggestion"] or "unresolved"}', flush=True)
    return dict(format='rallylens-review-1', match=request['match'], encoder=encoder.name,
                events=events)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--checkpoint', type=Path, default=Path('data/vjepa2/model.safetensors'))
    cli.add_argument('--vjepa21-repo', type=Path)
    cli.add_argument('--head', type=Path, required=True)
    cli.add_argument('--vision', type=Path, default=Path('data/vision'))
    cli.add_argument('--fit', type=Path, help='Reviewed stroke CSV with independent train/val/test splits')
    cli.add_argument('request', type=Path, nargs='?')
    cli.add_argument('movie', type=Path, nargs='?')
    cli.add_argument('--output', type=Path)
    args = cli.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    if args.fit:
        from research.probe import clip, manifest
        if args.head.exists():
            cli.error('Choose a new head path for training')
        rows = [r for r in manifest(args.fit) if r['split']=='train']
        encoder = VideoEncoder(args.checkpoint, args.vjepa21_repo)
        tokens = []
        for row in rows:
            rgb = clip(row['video'], row['contact'], row['crop'], size=384 if args.vjepa21_repo else 256)
            tokens.append(encoder.encoder.temporal(rgb) if args.vjepa21_repo else encode(rgb,encoder.net))
        head = fit_head(tokens, [family(r['shot']) for r in rows], encoder.name)
        with args.head.open('xb') as stream:
            np.savez_compressed(stream, **head)
        return
    if not args.movie or not args.request:
        cli.error('Provide a review request and the original video')
    out = args.output or args.request.with_suffix('.review.json')
    if out.exists() or args.request.stat().st_size>2_000_000:
        cli.error('Choose a new output and a request under 2 MB')
    request = json.loads(args.request.read_text())
    request_rows(request,args.movie)
    encoder = VideoEncoder(args.checkpoint, args.vjepa21_repo)
    with np.load(args.head, allow_pickle=False) as head:
        result = analyse(request, args.movie, encoder, dict(head),
                         Tracker(args.vision/'tracknet.onnx'), Rackets(args.vision))
    encoded = json.dumps(result, allow_nan=False, separators=(',',':'))
    with out.open('x') as f:
        f.write(encoded)
    print(f'Saved {out}')


if __name__ == '__main__':
    main()

