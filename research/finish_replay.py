"""Render a local portrait replay of selected personal overlaps and endings."""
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


def examples(items):
    """One usable crossing and a few contrasting reviews, if available."""
    overlaps = [r for r in items if any(f['reason']=='conflict' for f in r['fixes'])]
    if overlaps:
        r = max(overlaps,key=lambda q:len(q['fixes']))
        frames_seen = [v['frame'] for v in r['fixes'] if v['reason']=='conflict']
        k = max(frames_seen,key=lambda i:sum(abs(j-i)<=2 for j in frames_seen))
        yield r, r['start']+(k*5+2)/30, k
    for bounds, team in [('inside','far'), ('inside','near'), ('outside','near'), ('line review',None)]:
        candidates = [r for r in items if r['landing'] and r['landing']['bounds']==bounds
                      and r['likely_winner']==team]
        if candidates:
            r = min(candidates,key=lambda q:q['landing']['time_s']-q['events'][-1]['time_s'])
            yield r, r['landing']['time_s'], None


def description(r, k):
    if k is not None:
        return ('Two navy shirts', 'Player overlap', 'Watch the red shoes',
                ['Mint marks you behind your partner.', 'The tracker uses the shoes to keep',
                 'your positions separate.'])
    team = r['likely_winner']
    where = r['landing']['bounds']
    if where=='outside':
        return ('Beyond the line', 'Appears out', 'Likely point for the other side',
                ['Watch the first bounce by the sideline.', 'The shuttle appears to land outside',
                 'the doubles court.'])
    if team is None:
        return ('Too close to call', 'Line review', 'No point assigned',
                ['A few pixels change the line call.', 'Use the replay to judge the first',
                 'contact with the floor.'])
    if team=='far':
        return ('Your attack lands', 'Near court', 'Likely point for your pair',
                ['Follow the shuttle past the defender.', 'The ring marks the estimated impact',
                 'before the shuttle bounces.'])
    return ('The return lands', 'Far court', 'Likely point for the other side',
            ['Watch the return into your half.', 'The estimate uses the descent,',
             'bounce and where the shuttle stops.'])


def prepare(r, k, number, total):
    title, finding, lead, lines = description(r,k)
    canvas = Image.new('RGB',(720,1280),BG)
    d = ImageDraw.Draw(canvas)
    label(d,32,34,'RALLYLENS    /    RALLY REVIEW',22,MINT,True)
    label(d,688,34,f'{number:02}   /   {total:02}',22,MUTED,True,'rt')
    label(d,31,82,title,49,TEXT,True)
    label(d,32,560,'FAR COURT' if k is not None else 'ESTIMATED IMPACT',21,MUTED,True)
    label(d,688,555,finding,29,MINT if k is not None else GOLD,True,'rt')
    d.rounded_rectangle((20,620,700,1010),radius=20,fill=CARD)
    d.rectangle((82,659,224,970),fill='#174459')
    floor(d,82,659,23.2,True)
    label(d,152,638,'FAR',16,MUTED,True,'mm')
    label(d,152,989,'NEAR',16,MUTED,True,'mm')
    label(d,277,651,'CLOSE-UP',21,MUTED,True)
    label(d,33,1052,lead,33,GOLD,True)
    for i,line in enumerate(lines):
        label(d,33,1112+41*i,line,32,TEXT)
    return canvas


def targets(r,k):
    if k is not None:
        f = r['positions'][k]
        for name,color in [('far1',MINT),('far2',GOLD)]:
            yield f[name]['foot'], f[name]['xy'], color
    else:
        yield r['landing']['image_px'], r['landing']['court_m'], GOLD


def frame(base, bgr, r, k, t, paused):
    canvas = base.copy()
    d = ImageDraw.Draw(canvas)
    label(d,32,151,clock(t),24,MUTED,True)
    label(d,688,152,'FREEZE FRAME' if paused else 'HALF SPEED',21,GOLD if paused else MUTED,True,'rt')
    pts = list(targets(r,k))
    cx,cy = pts[0][0]
    # Keep the magnified patch fixed. The marker applies only to the freeze frame.
    x = int(np.clip(cx-145,0,670))
    y = int(np.clip(cy-(157 if k is not None else 126),0,325))
    crop = bgr[y*2:(y+215)*2,x*2:(x+290)*2]
    for tile,size,origin in [(bgr[112:1040],(720,348),(0,188)),(crop,(392,291),(277,691))]:
        rgb = cv2.cvtColor(cv2.resize(tile,size,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
        canvas.paste(Image.fromarray(rgb),origin)
    if paused:
        for (u,v),(xx,yy),color in pts:
            for a,b,rad in [(.75*u,188+(v-56)*.75,13),
                            (277+(u-x)*392/290,691+(v-y)*291/215,17)]:
                d.ellipse((a-rad,b-rad,a+rad,b+rad),outline=BG,width=5)
                d.ellipse((a-rad,b-rad,a+rad,b+rad),outline=color,width=3)
            a,b = 82+23.2*xx,659+23.2*yy
            d.ellipse((a-9,b-9,a+9,b+9),fill=color,outline=BG,width=2)
    return canvas.tobytes()


def render(movie, folder):
    report = json.loads((folder/'personal.json').read_text())
    if report['recording'] != identity(movie):
        raise ValueError('Replay source differs from the analyzed recording')
    cases = list(examples(report['rallies']))
    if not cases:
        raise ValueError('No suitable review examples')
    dest = folder/'RallyLens-Finishes.mp4'
    temp = dest.with_suffix('.tmp.mp4')
    cmd = ['ffmpeg','-y','-loglevel','error','-nostdin','-f','rawvideo','-pixel_format','rgb24',
           '-video_size','720x1280','-framerate','30','-i','-','-an','-c:v','libx264','-threads','4',
           '-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(temp)]
    index = 0
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for number,(r,t,k) in enumerate(cases,1):
            base = prepare(r,k,number,len(cases))
            before = min(73,int((t-r['start'])*30))
            count = before+26
            sequence = frames(movie,t-before/30,count/30,30,1920,height=1080)
            used = 0
            for j,im in enumerate(sequence):
                paused = j==before
                if paused:
                    print(r['id'],clock(index/30),clock(t),flush=True)
                rgb = frame(base,im,r,k,t+(j-before)/30,paused)
                for _ in range(61 if paused else 2):
                    proc.stdin.write(rgb)
                    index += 1
                used += 1
            if used<count-1:
                raise ValueError('Truncated recording window')
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Replay encoder failed')
    temp.replace(dest)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('movie',type=Path)
    ap.add_argument('--folder',type=Path,default=Path('data/phase14'))
    opts = ap.parse_args()
    render(opts.movie,opts.folder)
