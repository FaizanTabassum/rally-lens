"""Sandboxed batch ingestion for locally owned/licensed badminton videos.

The manifest must contain: url, filename, authorized. `authorized` must be YES.
Hosts must be listed in auto_sandbox/allowed_hosts.txt. Only direct HTTPS video
URLs are fetched. YouTube URLs are deliberately not accepted here.
"""
import argparse
import base64
import csv
import json
import re
import shutil
import time
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
import requests

from model import SHOTS
from server import Store

ROOT = Path(__file__).resolve().parent
BOX = ROOT / 'private' / 'auto_sandbox'
INBOX = BOX / 'inbox'
VIDEOS = BOX / 'videos'
INCOMING = BOX / 'downloads'
STATE = BOX / 'state.json'
MODEL = 'gemma4:e2b'
OLLAMA = 'http://127.0.0.1:11434'
MAX_BYTES = 100 * 1024**3
LABELS = {'smash':'Smash','clear':'Clear','drop':'Drop','lift':'Lift','drive':'Drive',
          'net shot':'Net shot','push':'Push','block':'Block','net kill':'Net kill',
          'serve':'Serve','pickup':'Pickup','no hit':'No hit'}


def safe_name(name):
    name = Path(name).name
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._ -]{0,100}\.mp4', name, re.I):
        raise ValueError(f'Unsafe video filename: {name}')
    return name


def allowed_hosts():
    path = BOX / 'allowed_hosts.txt'
    path.parent.mkdir(parents=True, exist_ok=True)
    return {x.strip().lower() for x in path.read_text().splitlines()
            if x.strip() and not x.strip().startswith('#')}


def validate_url(url, hosts):
    parsed = urlparse(url)
    if parsed.scheme != 'https' or not parsed.hostname or parsed.hostname.lower() not in hosts:
        raise ValueError('URL must be HTTPS and its host must appear in auto_sandbox/allowed_hosts.txt')
    if parsed.username or parsed.password:
        raise ValueError('Credentials in URLs are not accepted')


def download(url, path, hosts):
    validate_url(url, hosts)
    with requests.get(url, stream=True, timeout=(20, 60), allow_redirects=False) as response:
        if response.is_redirect:
            location = response.headers.get('Location', '')
            target = requests.compat.urljoin(url, location)
            validate_url(target, hosts)
            return download(target, path, hosts)
        response.raise_for_status()
        ctype = response.headers.get('Content-Type', '').lower()
        if not (ctype.startswith('video/') or path.suffix.lower() == '.mp4'):
            raise ValueError(f'Not served as a video ({ctype or "unknown type"})')
        expected = int(response.headers.get('Content-Length') or 0)
        if expected and expected + disk_usage() > MAX_BYTES:
            raise ValueError('The 100 GiB sandbox cap would be exceeded; batch stopped')
        with path.open('wb') as out:
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    out.write(chunk)
                    if disk_usage() > MAX_BYTES:
                        out.close(); path.unlink(missing_ok=True)
                        raise ValueError('The 100 GiB sandbox cap was reached; partial file removed')


def disk_usage():
    return sum(p.stat().st_size for folder in (INCOMING, VIDEOS)
               for p in folder.glob('*.mp4') if p.is_file() and not p.is_symlink())


def frames_for(path, start, duration):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError('Cannot decode video')
    frames = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        length = total / fps if fps else 0
        for t in np.linspace(start, min(start + duration, length - .01), 4):
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0, t) * 1000)
            ok, frame = cap.read()
            if ok:
                frame = cv2.resize(frame, (448, 256), interpolation=cv2.INTER_AREA)
                ok, encoded = cv2.imencode('.jpg', frame)
                if ok:
                    frames.append(base64.b64encode(encoded).decode())
    finally:
        cap.release()
    return frames, length


def suggest(images):
    prompt = ('Frames from a badminton video, in time order. Classify the main action only if a '
              'clear stroke contact is visible. Return JSON: {"action":"Smash|Clear|Drop|Lift|Drive|Net shot|Push|Block|Net kill|Serve|Pickup|No hit|uncertain",'
              '"confidence":0.0,"contact_frame":0,"player":"Near|Far|Left|Right|Unknown",'
              '"hand":"Left|Right|Unknown"}. contact_frame is 0..3. Never guess; use uncertain.')
    r = requests.post(OLLAMA + '/api/generate', json={'model':MODEL,'prompt':prompt,
        'images':images,'stream':False,'format':'json','options':{'temperature':0}},timeout=300)
    r.raise_for_status()
    item = json.loads(r.json()['response'])
    if item.get('action') not in LABELS and item.get('action') != 'uncertain':
        return None
    if item.get('player') not in ('Near','Far','Left','Right','Unknown') or item.get('hand') not in ('Left','Right','Unknown'):
        return None
    item['confidence'] = float(item.get('confidence',0))
    return item


def process_video(path, store, threshold, step):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    cap.release()
    accepted = skipped = 0
    for start in np.arange(0, max(0, duration-.4), step):
        images, _ = frames_for(path, float(start), .8)
        if len(images) < 3:
            skipped += 1; continue
        item = suggest(images)
        if not item or item['action'] not in LABELS or item['confidence'] < threshold:
            skipped += 1; continue
        player = item['player']
        hand = item['hand']
        if player == 'Unknown' or hand == 'Unknown':
            skipped += 1; continue
        contact = int(np.clip(item.get('contact_frame', 1), 0, 3))
        timestamp = float(start) + contact * .8 / 3
        row = dict(source=path.stem,t=timestamp,shot=LABELS[item['action']],
                   view='Unknown',player=player,hand=hand)
        store.save(row)
        accepted += 1
    return accepted, skipped


def load_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {'done':[], 'bytes':0,'videos':0}


def main():
    global MODEL, MAX_BYTES
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest',type=Path,default=INBOX/'sources.csv')
    ap.add_argument('--threshold',type=float,default=.93)
    ap.add_argument('--step-seconds',type=float,default=1.5)
    ap.add_argument('--cap-gib',type=float,default=100)
    ap.add_argument('--model',default=MODEL)
    args=ap.parse_args()
    MODEL=args.model; MAX_BYTES=int(args.cap_gib*1024**3)
    INBOX.mkdir(parents=True,exist_ok=True); VIDEOS.mkdir(parents=True,exist_ok=True); INCOMING.mkdir(parents=True,exist_ok=True)
    if not args.manifest.exists():
        args.manifest.write_text('url,filename,authorized\n')
        print('Created manifest:',args.manifest); return
    hosts=allowed_hosts()
    if not hosts: raise SystemExit('Add approved direct-download hosts to '+str(BOX/'allowed_hosts.txt'))
    if requests.get(OLLAMA+'/api/tags',timeout=5).status_code != 200:
        raise SystemExit('Start Ollama before running the pipeline: ollama serve')
    state=load_state(); store=Store(BOX,ROOT/'private'/'pose.task')
    with args.manifest.open(newline='',encoding='utf-8-sig') as f:
        entries=list(csv.DictReader(f))
    for entry in entries:
        url=entry.get('url','').strip(); name=safe_name(entry.get('filename',''))
        if entry.get('authorized','').strip().upper()!='YES':
            print('Skipped without authorized=YES:',name); continue
        if url in state['done']: continue
        target=INCOMING/name
        download(url,target,hosts)
        target.replace(VIDEOS/name)
        video=VIDEOS/name
        # scan only the sandbox videos and keep model/database isolated from normal trainer
        store.scan()
        if video.stem not in store.paths:
            raise RuntimeError('Downloaded file did not appear inside the dedicated sandbox')
        labeled,skipped=process_video(video,store,args.threshold,args.step_seconds)
        status=store.train()
        if not status.get('version'):
            print(f'{name}: {labeled} labels, {skipped} uncertain; model needs more examples in at least two classes. Video retained.')
            continue
        state['done'].append(url);state['bytes']+=video.stat().st_size;state['videos']+=1
        STATE.write_text(json.dumps(state,indent=2))
        # Only delete the exact downloaded copy in the dedicated sandbox after labels/model are saved.
        video.unlink()
        print(f"{name}: accepted={labeled}, uncertain={skipped}, trained={status['trained']}; sandbox copy deleted")
        if disk_usage() >= MAX_BYTES:
            print('Batch cap reached after completed training; stopping safely.')
            break
    print('Sandbox report:',json.dumps({**state,'active_video_bytes':disk_usage(),'model':str(BOX/'model.json')},indent=2))


if __name__=='__main__': main()
