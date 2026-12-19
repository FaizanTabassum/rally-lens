"""Render reviewed examples as a silent, phone-size MP4."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

from research.doubles_tactics import clock
from research.doubles_view import BG, CARD, TEXT, MUTED, MINT, GOLD, SKY, label, floor
from research.flight import identity
from research.vision_scan import frames

COLORS = dict(far1=MINT, far2=GOLD, near1=SKY, near2=SKY)


def crop(im, rect, size):
    x, y, w, h = rect
    bgr = cv2.resize(im[y*2:(y+h)*2, x*2:(x+w)*2], size, interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def panel(case, index, total):
    _, _, title, tip, lines, _ = case
    im = Image.new('RGB', (720, 1280), BG)
    d = ImageDraw.Draw(im)
    label(d, 32, 34, 'RALLYLENS    /    DOUBLES', 22, MINT, True)
    label(d, 688, 34, f'{index+1:02}   /   {total:02}', 22, MUTED, True, 'rt')
    label(d, 30, 82, title, 49, TEXT, True)
    for x, color, name in [(32, MINT, 'You'), (180, GOLD, 'Partner'), (405, SKY, 'Opponents')]:
        d.ellipse((x, 556, x+18, 574), fill=color)
        label(d, x+30, 552, name, 26, TEXT, True)
    d.rounded_rectangle((20, 610, 700, 1016), radius=24, fill=CARD)
    d.rectangle((53, 636, 215, 991), fill='#164555')
    floor(d, 53, 636, 26.5, True)
    label(d, 253, 634, 'FAR COURT    /    CLOSE-UP', 20, MUTED, True)
    label(d, 253, 900, 'YOUR FORMATION', 20, MUTED, True)
    label(d, 32, 1050, tip, 32, GOLD, True)
    for i, line in enumerate(lines.splitlines()):
        label(d, 32, 1105+42*i, line, 33, TEXT)
    return im


def render(base, case, video_frame, now, positions, shape, freeze):
    canvas = base.copy()
    draw = ImageDraw.Draw(canvas)
    canvas.paste(crop(video_frame, (0, 85, 960, 432), (720, 324)), (0, 194))
    canvas.paste(crop(video_frame, (case[-1], 153, 420, 210), (420, 210)), (253, 670))
    label(draw, 32, 152, clock(now), 24, MUTED, True)
    label(draw, 688, 152, 'FREEZE FRAME' if freeze else 'HALF SPEED', 21,
          GOLD if freeze else MUTED, True, 'rt')
    for slot, item in positions.items():
        color = COLORS[slot]
        x, y = item['xy']
        x, y = 53+26.5*x, 636+26.5*y
        draw.ellipse((x-10, y-10, x+10, y+10), fill=color, outline=BG, width=2)
        if slot.startswith('far'):
            x, y = item['foot']
            x, y = .75*x, 194+.75*(y-85)+9
            draw.polygon([(x, y-4), (x-10, y+10), (x+10, y+10)], fill=color, outline=BG, width=1)
    label(draw, 253, 941, shape['shape'].capitalize() if shape else 'Partial view', 33,
          MINT if shape else MUTED, True)
    return canvas.tobytes()


def reel(video, folder):
    cases = json.loads((folder/"replay-cases.json").read_text())
    if not cases:
        raise ValueError("Select at least one reviewed example")
    data = json.loads((folder/'personal.json').read_text())
    by_id = {r['id']: r for r in data['rallies']}
    src = identity(video)
    for name, t, *_ in cases:
        with np.load(folder/'scans'/(name+'.npz')) as cache:
            if json.loads(cache['key'].item())[0] != src:
                raise ValueError('Use the recording associated with the reviewed examples')
        r = by_id[name]
        if not r['start'] <= t <= r['end']:
            raise ValueError('Review timing changed')
    dest = folder/'RallyLens-Doubles.mp4'
    temp = dest.with_suffix('.tmp.mp4')
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-nostdin', '-f', 'rawvideo', '-pixel_format',
           'rgb24', '-video_size', '720x1280', '-framerate', '30', '-i', '-', '-an', '-c:v',
           'libx264', '-threads', '4', '-preset', 'veryfast', '-crf', '17', '-pix_fmt', 'yuv420p',
           '-movflags', '+faststart', str(temp)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for index, case in enumerate(cases):
            name, t = case[:2]
            r = by_id[name]
            base = panel(case, index, len(cases))
            before = min(55, int((t-r['start'])*30))
            after = min(47, int((r['end']-t)*30))
            clip = frames(video, t-before/30, (before+after)/30, 30, 1920, height=1080)
            total = 0
            for j, frame in enumerate(clip):
                now = t+(j-before)/30
                k = round((now-r['start'])*data['hz'])
                seen = 0 <= k < len(r['positions'])
                people = r['positions'][k] if seen else {}
                shape = r['formations']['far'][k] if seen else None
                raw = render(base, case, frame, now, people, shape, j == before)
                for _ in range(55 if j == before else 2):
                    proc.stdin.write(raw)
                total += 1
            if total < before+after-1:
                raise ValueError('Truncated replay')
        proc.stdin.close()
        if proc.wait():
            raise OSError('Video encoding failed')
    temp.replace(dest)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('movie', type=Path)
    ap.add_argument('--folder', type=Path, default=Path('data/phase13'))
    args = ap.parse_args()
    reel(args.movie, args.folder)

