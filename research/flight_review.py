"""Verify a yellow-shuttle scan against a player's wrist and make a local film review."""
import argparse
import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from html import escape
import json
import os
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np


from research.flight import identity, trajectories, turns, classify_turn
from research.verify_windows import detector, target
from research.service import release_events


def proposals(cache, video):
    with np.load(cache, allow_pickle=False) as data:
        if str(data['source']) != identity(video):
            raise ValueError('Source changed since scanning')
        times, fps, points = data['times'], float(data['fps']), data['points']
        if not len(times) or len(times) != int(data.get('decoded_frames', len(times))):
            raise ValueError('Incomplete timestamp cache')
    if not 15 <= fps <= 120:
        raise ValueError('Use 15 to 120 fps footage')
    lines = list(trajectories(points, fps))
    events = turns(lines, fps)
    extra = list(release_events(points,lines,events,fps))
    return times, fps, sorted(events+extra,key=lambda e:e['frame']), len(lines)


def sample_frames(video, time, fps, step, half):
    """Frame-number seeks drift on mobile variable-rate captures. Align by presentation time."""
    first = time - half*step/fps
    if first < 0:
        return []
    for margin in (.15, 1.0):
        video.set(cv2.CAP_PROP_POS_MSEC, max(0.,first-margin)*1000)
        frames = []
        for _ in range(round((margin+2)*fps) + 2*half*step):
            if not video.grab():
                return []
            stamp = video.get(cv2.CAP_PROP_POS_MSEC)/1000
            expected = first + len(frames)*step/fps
            if stamp < expected-.5/fps:
                continue
            if stamp > expected+.8/fps:
                break
            ok, b = video.retrieve()
            if not ok:
                return []
            frames.append(b)
            if len(frames) == 2*half+1:
                return frames
    return []


def verify(video, event, fps, pose_model, model, navy):
    step = max(1, round(fps/15))
    rate = fps/step
    half = round(.70*rate)
    frames = sample_frames(video,event['time'],fps,step,half)
    if not frames:
        return None
    height = frames[0].shape[0]
    if navy:
        # Cheaply reject distant flights before running the multi-person landmarker.
        near = False
        for b in frames[half-1:half+2]:
            small = cv2.resize(b, (640,360), interpolation=cv2.INTER_AREA)
            blue, green, red = cv2.split(small.astype('int16'))
            x = int(event['x'] * 640 * height/(360*b.shape[1]))
            y = int(event['y'])
            mask = (blue-red>32) & (blue-green>14) & (red<105) & (blue>60)
            if mask[max(115,y-110):y+200,max(0,x-165):x+165].sum() >= 120:
                near = True
                break
        if not near:
            return None
    poses = []
    previous = None
    for b in frames:
        p = target(b, pose_model, previous, navy)
        if p is not None:
            previous = p
            p = p.copy()
            p[:,:2] *= 360/height
        poses.append(p)
        if p is None and len(poses)>=3 and all(a is None for a in poses[-3:]):
            previous = None
    row = classify_turn(event, poses, half, rate, model)
    if row is None:
        return None
    row['visibility'] = round(sum(p is not None for p in poses)/len(poses), 2)
    row['pose_rate'] = rate
    b = frames[half]
    image = cv2.resize(b, (round(b.shape[1]*360/height),360), interpolation=cv2.INTER_AREA)
    for key, color in [('incoming',(250,194,80)), ('outgoing',(55,230,255))]:
        pts = [[x,y] for t,x,y in event[key] if abs(t-event['frame']) <= .24*fps]
        for x,y in pts:
            cv2.circle(image, (round(x),round(y)), 2, color, -1, cv2.LINE_AA)
    cv2.circle(image, (round(event['x']),round(event['y'])), 8, (255,255,255), 1, cv2.LINE_AA)
    if poses[half] is not None:
        mid = poses[half][11:13,:2].mean(0).round().astype(int)
        cv2.circle(image, tuple(mid), 6, (105,245,115), 2, cv2.LINE_AA)
    return row, image, np.array([p if p is not None else np.zeros((33,3)) for p in poses], dtype='f')


def analyze(video, cache, pose_model, weights, out, navy, workers=1):
    times, fps, events, lines = proposals(cache,video)
    print(len(times), 'frames', lines, 'arcs', len(events), 'turns', flush=True)
    out.mkdir(exist_ok=True, parents=True)
    cap = cv2.VideoCapture(str(video))
    # The scan already checked playable frames. MP4 metadata may include trimmed frames.
    if not cap.isOpened() or abs(cap.get(5)-fps) > .01:
        cap.release()
        raise ValueError('Video/cache mismatch')
    cap.release()
    model = json.loads(weights.read_text())
    summary = dict(frames=len(times), fps=fps, seconds=float(times[-1]), arcs=lines,
                   turns=len(events), version=model['version'], navy=navy)
    for event in events:
        event['time'] = float(times[event['frame']])
    (out/'turns.json').write_text(json.dumps(events))
    digest = hashlib.sha256()
    for path in (Path(__file__),Path(__file__).with_name('flight.py'),Path(__file__).with_name('verify_windows.py'),
                 Path('predict.py'),Path('replay.py'),pose_model,weights):
        digest.update(path.read_bytes())
    digest.update(f'{identity(video)}:{navy}:{fps}'.encode())
    checked = out / '.checks' / digest.hexdigest()[:16]
    checked.mkdir(exist_ok=True, parents=True)

    def batch(events):
        cap = cv2.VideoCapture(str(video))
        results = []
        try:
            with detector(pose_model) as landmarker:
                for event in events:
                    frame = event['frame']
                    token = hashlib.sha256(json.dumps(event).encode()).hexdigest()[:16]
                    saved = checked/f'{frame}-{token}.json'
                    if saved.exists():
                        row = json.loads(saved.read_text())
                        if row is None:
                            continue
                        if (out/f'{frame}.jpg').exists() and (out/f'{frame}.npy').exists():
                            row['t'] = round(float(times[frame]),4)
                            results.append(row)
                            continue
                    result = verify(cap, event, fps, landmarker, model, navy)
                    if result is None:
                        saved.write_text("null")
                        continue
                    row, image, poses = result
                    frame = event['frame']
                    row.update(frame=frame, t=round(float(times[frame]), 4))
                    np.save(out/f'{frame}.npy', poses)
                    if not cv2.imwrite(str(out/f'{frame}.jpg'), image):
                        raise IOError('Unable to write preview')
                    saved.write_text(json.dumps(row))
                    results.append(row)
        finally:
            cap.release()
        return results

    rows = []
    chunks = [events[i:i+25] for i in range(0,len(events),25)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(batch, chunks)):
            rows.extend(result)
            print(min((i+1)*25,len(events)), 'of', len(events), len(rows), 'with pose evidence', flush=True)
    summary.update(proposals=len(rows), suggestions=dict(Counter(r['stroke'] for r in rows)))
    (out/'summary.json').write_text(json.dumps(summary, indent=2))
    (out/'events.json').write_text(json.dumps(rows, indent=2))
    print(summary)
    report(video, out)


def identity_warning(image, poses):
    """Flag ambiguous navy-shirt targets before displaying a shot suggestion."""
    q = poses[len(poses)//2]
    torso = q[[11,12,23,24]]
    if min(torso[:,2]) < .4:
        return 'Torso hidden at contact'
    sizes = np.linalg.norm(poses[:,11:13,:2].mean(1)-poses[:,23:25,:2].mean(1),axis=1)
    if not (sizes>0).any() or np.median(sizes[sizes>0]) < .08*image.shape[0]:
        return 'Distant player'
    x,y = torso[:,:2].mean(0).round().astype(int)
    r = max(3,round(np.ptp(torso[:,1])*.3))
    patch = image[max(0,y-r):y+r,max(0,x-r):x+r].astype(int)
    blue,green,red = patch.transpose(2,0,1)
    colors = red[(blue-red>32)&(blue-green>12)]
    if len(colors)<5 or np.median(colors)>85:
        return 'Shirt color unclear'
    return ''


def report(video, out):
    assets = Path(__file__).with_name('review')
    summary = json.loads((out/'summary.json').read_text())
    rows = json.loads((out/'events.json').read_text())
    player = 'Navy blue' if summary['navy'] else 'Near player'
    shots = json.loads((assets/'shots.json').read_text())
    marked = out/'visual-review.json'
    prior = json.loads(marked.read_text()) if marked.exists() else []
    values = json.dumps([shots,prior,video.stem,player]).replace('<',r'\u003c')
    src = quote(os.path.relpath(video.resolve(), out.resolve()))
    decisions = {r['t']:r['shot'] for r in prior if r.get('player')==player and r.get('source')==video.stem and r.get('shot')}
    warnings = {}
    tracked = 'sample_rate' in summary
    if tracked or summary['navy']:
        for row in rows:
            i = row['frame']
            warning = row.get('identity_warning')
            if warning is None and summary['navy']:
                warning = identity_warning(cv2.imread(str(out/f'{i}.jpg')),np.load(out/f'{i}.npy'))
            if warning:
                warnings[i] = warning
    (out/'identity-warnings.json').write_text(json.dumps(warnings,indent=2))
    options = ''.join(f'<option value="{escape(k)}">{escape(k)} ({v})</option>'
                      for k,v in sorted(summary['suggestions'].items()))
    unit = 'Sample' if tracked else 'Frame'
    detail = extra = ''
    offset = 0
    playback_rate = summary['fps']
    if tracked:
        extra = '<option value="serves">All serve suggestions</option><option value="racket">Racket matched</option><option value="draft">Drafts</option><option value="suggested">Shot suggested</option>'
        detail = f"""<p>From {summary['start']:.1f} s for {summary['seconds']:.1f} s · {summary['sample_rate']:.2f} samples/s ·
        {summary['observed']:,} tracked · {summary['interpolated']:,} interpolated · {summary['rackets']} racket matches · {summary['drafts']} drafts</p>
        <p>Magenta shows a matched racket. Timing offsets are relative to contact. A color-based contact can appear during a gap in the main shuttle track.
        Review the hitter and flight before accepting a shot. Only your selections go into the export.</p>
        <p><a href="shuttle.csv">Shuttle track</a> · <a href="auto-labels.json">Machine labels</a></p>"""
        if (out/'preview.mp4').exists():
            detail += f'<p>Showing the annotated sample. <a href="{src}">Open original recording</a></p>'
            src='preview.mp4'
            offset=summary['start']
            playback_rate=summary['sample_rate']
    page = [f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Rally Lens · Flight review</title><style>{(assets/'style.css').read_text()}
    header{{position:sticky;top:0;background:#0d2029;padding:5px 0;z-index:1}}
    a{{color:#91f4cc}} .flag{{color:#ffd25c}}
    video{{width:100%;max-height:35vh;background:black}}button,select{{font-size:14px;padding:8px}}
    h1{{font-size:30px;margin:10px 0}}p{{line-height:1.5}}.hint{{color:#91f4cc}}
    #filter{{display:inline;width:auto}}#mark{{color:#ffd25c}}article{{scroll-margin-top:48vh}}
    </style><body data-download="visual-review.json">
    <h1>Rally Lens · Flight review</h1><p>{escape(video.stem)} · {player} · {summary['frames']:,} {unit.lower()}s · {len(rows)} proposals</p>{detail}
    <p>{len(warnings)} player checks · Separate visual labels appear first. Possible strokes are unverified.</p>
    <p>Blue shows the approach, yellow the exit. White marks the estimated contact.
    Green marks the tracked player when visible. Check the hitter before labeling.
    Pose scores describe the model alone. All suggestions need review.</p>
    <header><video id="film" muted controls playsinline preload="metadata" src="{src}"></video>
    <div><button id="prev">−1 frame</button><button id="next">+1 frame</button>
    <button id="slow">Replay ¼×</button> <span id="mark"></span>
    <select id="filter" aria-label="Filter shot"><option value="">All proposals</option><option value="identity">Check player</option><option value="pending">Needs a label</option><option value="excluded">Reviewed no hit</option>{extra}{options}</select></div></header>"""]
    for row in rows:
        t = row['t']
        stroke = escape(row['stroke'])
        pose = escape(row['pose'])
        decision = decisions.get(t)
        warning = warnings.get(row['frame'])
        title = 'Reviewed · '+escape(decision) if decision else ('Check player' if warning else stroke)
        hint = ('Check player · '+warning) if warning else f"{row['flight']} · pose estimate {pose} {row['pose_score']:.0%}"
        auto = row.get('automatic',{})
        racket = row.get('racket')
        shot, variation = escape(auto.get('shot','')),escape(auto.get('variation',''))
        machine = ''
        if tracked:
            rinfo = (f"Racket at {racket['delta_ms']:+d} ms · detector score {racket['score']:.0%}"
                     if racket else 'No matched racket')
            label = ' · '.join(filter(None,[shot,variation])) or ('Check hitter before assigning a shot' if warning else 'No automatic shot')
            action = '<button type="button" class="accept">Use suggestion</button>' if shot and not warning else ''
            issues = ' · '.join(map(escape,auto.get('reasons',[])))
            release = escape(row.get('release_evidence',''))
            if release:rinfo += ' · Release evidence from '+release
            if row.get('stroke_evidence') and not warning:
                rinfo += ' · '+escape(row['stroke_evidence'])
            if row.get('server_recovered'):rinfo += ' · Player found in a tighter crop'
            machine = f"""<p>{escape(auto.get('status','review')).title()} · {label} {action}</p>
            <p>{rinfo} · {escape(row['source'])} · {row['exit_speed_px_s']} px/s in the 360p view</p>
            <p class="flag">{issues}</p>"""
        page.append(f"""<article id="s{row['frame']}" data-auto="{shot}" data-variation="{variation}" data-status="{escape(auto.get('status',''))}" data-racket="{int(bool(racket))}" data-time="{t}" data-stroke="{stroke}" data-check="{int(bool(warning))}">
        <h2>{int(t//60):02}:{t%60:06.3f} · {title} <button onclick="cue({t})">View contact</button></h2>
        <img loading="lazy" alt="{unit} {row['frame']} with shuttle trajectory" src="{row['frame']}.jpg">
        <p class="hint">{unit} {row['frame']} · {hint} · {row['visibility']:.0%} pose coverage</p>{machine}</article>""")
    page.append("""<footer><span id="count"></span> <button id="save">Export reviewed labels</button>
    <details><summary>Copy JSON</summary><textarea readonly></textarea></details></footer>""")
    page.append(f'<script>const [shots,prior,source,player]={values};const fps={playback_rate},offset={offset};')
    page.append((assets/'fields.js').read_text())
    page.append("""
    const film=document.querySelector('#film'),filter=document.querySelector('#filter')
    let contact=0,stopAt=Infinity
    function cue(t){contact=t-offset;film.pause();stopAt=Infinity;film.playbackRate=1;film.currentTime=contact+.2/fps}
    function step(d){film.pause();stopAt=Infinity;film.currentTime=Math.max(0,film.currentTime+d/fps)}
    document.querySelector('#prev').onclick=()=>step(-1)
    document.querySelector('#next').onclick=()=>step(1)
    document.querySelector('#slow').onclick=()=>{
      film.currentTime=Math.max(0,contact-.65);stopAt=contact+.65;film.playbackRate=.25;film.play()
    }
    film.ontimeupdate=()=>{
      if(film.currentTime>=stopAt){film.pause();stopAt=Infinity}
      document.querySelector('#mark').textContent=(film.currentTime+offset).toFixed(3)+' s'
    }
    filter.onchange=()=>{
      for(const c of cards){
        const choice=c.querySelector('[name="shot"]').value
        c.hidden=filter.value==='serves'?c.dataset.auto!=='Serve':filter.value==='racket'?c.dataset.racket!=='1':filter.value==='draft'?c.dataset.status!=='draft':
          filter.value==='suggested'?!c.dataset.auto:filter.value==='identity'?c.dataset.check!=='1':filter.value==='pending'?!!choice:filter.value==='excluded'?choice!=='No hit':
          !!filter.value&&c.dataset.stroke!==filter.value
      }
    }
    function openContact(){
      const card=document.getElementById(location.hash.slice(1))
      const active=cards.includes(card)?card:cards[0]
      if(active)cue(Number(active.dataset.time))
    }
    openContact()
    window.addEventListener('hashchange',openContact)
    </script></body>""")
    (out/'review.html').write_text('\n'.join(page))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('video','cache','pose_model','weights','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--navy', action='store_true')
    parser.add_argument('--workers',type=int,default=1,choices=range(1,5))
    args = parser.parse_args()
    analyze(**vars(args))
