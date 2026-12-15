"""Create a local, human-reviewed video label queue using Ollama Vision."""
import argparse
import base64
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import requests

CLASSES = ['clear', 'drop', 'smash', 'drive', 'lift', 'push', 'block',
           'net shot', 'cross-net', 'net kill', 'short serve', 'long serve', 'unknown']
PROMPT = ('You are assisting with badminton video annotation. Inspect this contact-centered '
          'clip for the visible hitter. Return JSON only with keys stroke, backhand, confidence, '
          'evidence. stroke must be one of: ' + ', '.join(CLASSES) + '. backhand must be '
          'backhand, forehand, or unknown. Confidence is 0..1. If contact or technique is not '
          'clear, use unknown and low confidence. Do not infer unseen details.')


def sample_frames(path, count=6):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f'Cannot open video: {path}')
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    samples = []
    for index in sorted(set(int(x) for x in __import__('numpy').linspace(0, max(0,total-1), count))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if ok:
            frame = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
            ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok:
                samples.append(base64.b64encode(encoded).decode())
    cap.release()
    if not samples:
        raise ValueError(f'No readable frames in {path}')
    return samples


def suggest(path, model, endpoint):
    payload = {'model': model, 'prompt': PROMPT, 'images': sample_frames(path),
               'stream': False, 'format': 'json', 'options': {'temperature': 0}}
    response = requests.post(endpoint.rstrip('/') + '/api/generate', json=payload, timeout=600)
    response.raise_for_status()
    value = json.loads(response.json()['response'])
    if value.get('stroke') not in CLASSES or value.get('backhand') not in ('backhand','forehand','unknown'):
        raise ValueError('Vision model returned invalid label values')
    value['confidence'] = max(0.0, min(1.0, float(value.get('confidence',0))))
    return value


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('videos', nargs='+', type=Path)
    ap.add_argument('--queue', type=Path, default=Path('data/local_labels.csv'))
    ap.add_argument('--model', default=os.getenv('VISION_MODEL','qwen2.5vl:3b'))
    ap.add_argument('--endpoint', default='http://127.0.0.1:11434')
    ap.add_argument('--threshold', type=float, default=.72,
                    help='Below this confidence, require an explicit review decision')
    args = ap.parse_args()
    args.queue.parent.mkdir(parents=True,exist_ok=True)
    exists = args.queue.exists()
    with args.queue.open('a',newline='',encoding='utf-8') as f:
        fields=['video','suggested_stroke','suggested_hand','confidence','evidence','reviewed','stroke','hand','model']
        writer=csv.DictWriter(f,fieldnames=fields)
        if not exists: writer.writeheader()
        for video in args.videos:
            try:
                result=suggest(video,args.model,args.endpoint)
            except Exception as exc:
                print(f'{video}: {exc}',file=sys.stderr); continue
            print(f"\n{video}\nSuggestion: {result['stroke']} / {result['backhand']} "
                  f"({result['confidence']:.0%}) — {result.get('evidence','')}")
            default = 'y' if result['confidence'] >= args.threshold and result['stroke'] != 'unknown' else 'n'
            answer=input(f"Accept suggestion? [y/n/edit, default {default}]: ").strip().lower() or default
            stroke,hand,reviewed='','',False
            if answer=='y': stroke=result['stroke']; hand=result['backhand']; reviewed=True
            elif answer=='edit':
                stroke=input(f"Stroke {CLASSES}: ").strip()
                hand=input('Hand [backhand/forehand/unknown]: ').strip()
                reviewed=stroke in CLASSES and hand in ('backhand','forehand','unknown')
            writer.writerow({'video':str(video.resolve()),'suggested_stroke':result['stroke'],
                'suggested_hand':result['backhand'],'confidence':result['confidence'],
                'evidence':result.get('evidence',''),'reviewed':str(reviewed).lower(),
                'stroke':stroke,'hand':hand,'model':args.model})
            f.flush()
    print(f'Label queue saved to {args.queue}')


if __name__=='__main__': main()
