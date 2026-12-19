"""Render local doubles court maps from paired positions at a common clock."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from research.doubles_tactics import FORMATIONS

BG, CARD, TEXT, MUTED = '#071727', '#10283d', '#f2f8fd', '#adc4d7'
MINT, GOLD, SKY, ROSE = '#5fe3c4', '#ffca6e', '#74aff9', '#ef9389'
COLORS = [MINT, GOLD, SKY, ROSE]


@lru_cache(maxsize=40)
def font(size, bold=False):
    name = 'Arial Bold.ttf' if bold else 'Arial.ttf'
    fallback = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    for target in (Path('/System/Library/Fonts/Supplemental')/name, fallback):
        try:
            return ImageFont.truetype(str(target), size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def label(draw, x, y, value, size, color=TEXT, bold=False, anchor='lt'):
    draw.text((x, y), value, font=font(size, bold), fill=color, anchor=anchor)


def floor(draw, left, top, scale, full=False):
    def line(x1, y1, x2, y2, width=2, color='#bddee2'):
        draw.line((left+x1*scale, top+y1*scale, left+x2*scale, top+y2*scale),
                  fill=color, width=width)
    end = 13.4 if full else 6.7
    for x in (0, .46, 5.64, 6.10):
        line(x, 0, x, end)
    for y in ([0, .76, 4.72] + ([8.68, 12.64, 13.4] if full else [])):
        line(0, y, 6.1, y)
    line(3.05, 0, 3.05, 4.72)
    if full:
        line(3.05, 8.68, 3.05, 13.4)
    line(0, 6.7, 6.1, 6.7, 5, TEXT)


def paired_points(data, side, members):
    for r in data['rallies']:
        for sample, shape in zip(r['positions'], r['formations'][side], strict=True):
            if shape is None:
                continue
            for n in members:
                x, y = sample[side+str(n)]['xy']
                yield x, y if side == 'far' else 13.4-y


def intensity(points):
    # At 20 px/m the padding includes the full kernel around off-court centres.
    density = np.zeros((135+48, 123+48), 'f')
    for x, y in points:
        i, j = round(y*20)+24, round(x*20)+24
        if 0 <= i < len(density) and 0 <= j < density.shape[1]:
            density[i, j] += 1
    density = cv2.GaussianBlur(density, (41, 41), 6.5)[24:-24, 24:-24]
    return density/max(float(density.max()), 1e-9)


def heat(points, scale):
    u = intensity(points)
    palette = [(15, 46, 67), (25, 77, 108), (18, 143, 149), (73, 217, 185), (255, 222, 132)]
    rgb = np.stack([np.interp(u, [0, .075, .28, .56, 1], colors)
                    for colors in zip(*palette)], axis=-1)
    return Image.fromarray(rgb.astype('uint8')).resize((round(6.1*scale)+1, round(6.7*scale)+1),
                                                       Image.Resampling.BICUBIC)


def draw_maps(data):
    personal = data['profile'] == 'personal'
    summary = data['summary']
    n = summary['frames']
    im = Image.new('RGB', (1080, 1800), BG)
    draw = ImageDraw.Draw(im)
    label(draw, 54, 45, 'RALLYLENS    /    DOUBLES', 27, MINT, True)
    label(draw, 1026, 45, 'PERSONAL' if personal else 'SMASH HUT', 27, MUTED, True, 'rt')
    label(draw, 52, 104, 'Where you played' if personal else 'Court positions', 66, TEXT, True)
    label(draw, 55, 193, f"{summary['rallies']} excerpts   /   {n:,} samples at {data['hz']} Hz   /   "
          f"{summary['all_four']/max(n, 1):.0%} with all four", 32, MUTED)
    names = ['You · red shoes', 'Your partners', 'Your pair', 'Opponents'] if personal else [
        'Blue shirt', 'Grey shirt', 'Far pair', 'Near pair']
    for i, (name, side, ids) in enumerate(zip(names, ['far']*3+['near'], [[1], [2], [1, 2], [1, 2]])):
        x, y = 55+505*(i % 2), 263+540*(i//2)
        count = summary[side]['observed']
        label(draw, x, y, name, 38, TEXT, True)
        label(draw, x+465, y+4, f'{count/max(1,n):.0%}', 33, MINT if count >= .6*n else GOLD, True, 'rt')
        im.paste(heat(paired_points(data, side, ids), 67), (x+28, y+58))
        floor(draw, x+28, y+58, 67)
        if not count:
            label(draw, x+232, y+268, 'No paired samples', 31, TEXT, True, 'mm')
    label(draw, 55, 1348, 'Pair formations', 39, TEXT, True)
    label(draw, 1024, 1355, 'Share of paired samples', 27, MUTED, False, 'rt')
    for i, (name, color) in enumerate(zip(['Side by side', 'Front–back', 'Staggered', 'Close'], COLORS)):
        x = [55, 322, 582, 848][i]
        draw.ellipse((x, 1415, x+18, 1433), fill=color)
        label(draw, x+30, 1411, name, 28, MUTED)
    for i, side in enumerate(('far', 'near')):
        s = summary[side]
        y = 1463+i*65
        label(draw, 55, y+7, names[2+i], 30, TEXT, True)
        x = 278
        for key, color in zip(FORMATIONS, COLORS):
            share = s['shapes'].get(key, 0)/max(1, s['observed'])
            end = x+746*share
            if share:
                draw.rectangle((x, y, end, y+43), fill=color)
            if share > .095:
                label(draw, (x+end)/2, y+22, f'{share:.0%}', 26, BG, True, 'mm')
            x = end
    draw.line((55, 1603, 1025, 1603), fill='#31485d', width=2)
    label(draw, 55, 1630, 'Net at the bottom of each map. Left is camera left.', 29, MUTED)
    label(draw, 55, 1677, 'Gold marks the busiest areas within each map.', 29, MUTED)
    label(draw, 55, 1724, 'Map % counts samples with both partners tracked.' if personal else
          'Map % shows paired coverage. Limited observations.', 29, MINT if personal else GOLD, True)
    return im


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--folder', type=Path, default=Path('data/phase13'))
    folder = ap.parse_args().folder
    for profile, name in [('personal', 'RallyLens'), ('match', 'Smash-Hut')]:
        data = json.loads((folder/(profile+'.json')).read_text())
        draw_maps(data).save(folder/(name+'-Court.png'))

