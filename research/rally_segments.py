"""Form possible exchanges from moving shuttle samples, then link contacts to players."""
import csv
import json
from pathlib import Path

import numpy as np

from research.court_tracking import calibrate, positions


def flight(turn, hz):
    """Measure the early flight in the image, without projecting it onto the floor."""
    a = np.array(turn['outgoing'],dtype=float)
    if len(a)<4 or not np.isfinite(a).all() or np.any(np.diff(a[:,0])<=0):
        return None
    a = a[:max(5,round(.35*hz))]
    velocity = np.diff(a[:,1:],axis=0)/np.diff(a[:,0,None],axis=0)*hz
    # Fast smashes can cover more than 65 pixels per frame. A discontinuity
    # must also deviate from the local direction of travel.
    unit = velocity/np.maximum(1,np.linalg.norm(velocity,axis=1,keepdims=True))
    alignment = (unit[1:]*unit[:-1]).sum(axis=1)
    coherent = np.maximum(np.r_[0,alignment],np.r_[alignment,0])>.85
    jumps = np.flatnonzero((np.linalg.norm(velocity,axis=1)>1950) & ~coherent)
    if len(jumps):
        a = a[:jumps[0]+1]
    if len(a)<4:
        return None
    t = (a[:,0]-a[0,0])/hz
    pts = a[:,1:3]
    steps = np.diff(pts,axis=0)
    distance = np.linalg.norm(steps,axis=1)
    speed = np.median(distance/np.diff(t))
    direct = np.linalg.norm(pts[-1]-pts[0])/max(1.,distance.sum())
    # Fit a short arc. Do not extrapolate its landing point.
    poly = np.column_stack((np.ones(len(t)), t, t*t))
    coef = np.linalg.lstsq(poly,pts,rcond=None)[0]
    error = np.sqrt(np.mean(np.sum((poly@coef-pts)**2,axis=1)))
    dy = pts[-1,1]-pts[0,1]
    shape = 'rising' if dy<-12 else 'falling' if dy>12 else 'flat'
    return dict(direction=shape,px_s=round(float(speed)),directness=round(float(direct),3),
                residual_px=round(float(error),2),span_s=round(float(t[-1]),3),
                arc_px=round(float(coef[2,1]*t[-1]**2/4),1),
                reliable=bool(speed>=85 and direct>.60 and error<9 and t[-1]>=.095))


def moving_runs(samples, hz, cuts):
    """Split at gaps, jumps and camera cuts. Ignore held shuttles and floor noise."""
    if not len(samples):
        return
    ids = samples[:,0]
    delta = np.diff(ids)
    if np.any(delta<=0) or not np.isfinite(samples).all():
        raise ValueError('Shuttle samples must be finite and ordered')
    step = np.linalg.norm(np.diff(samples[:,1:],axis=0),axis=1)
    breaks = (delta>.135*hz)|(step>65*delta*30/hz)
    for c in cuts:
        breaks |= (ids[:-1]<c)&(ids[1:]>=c)
    for run in np.split(samples,np.flatnonzero(breaks)+1):
        if len(run)<5:
            continue
        # Use a short displacement to reject jitter in an otherwise stationary track.
        step = max(1,round(.08*hz))
        speed = np.linalg.norm(run[step:,1:]-run[:-step,1:],axis=1)*hz/(run[step:,0]-run[:-step,0])
        moving = np.flatnonzero(speed>65)
        if not len(moving):
            continue
        for group in np.split(moving,np.flatnonzero(np.diff(moving)>.36*hz)+1):
            part = run[group[0]:group[-1]+step+1]
            if len(part)>=5 and np.linalg.norm(np.ptp(part[:,1:],axis=0))>27:
                yield part


def segments(samples, hz, cuts, net_y):
    """Times bound the detected flight only. One flight can be a transfer between points."""
    runs = []
    for run in moving_runs(samples,hz,cuts):
        if run[:,2].min()>net_y+20:
            continue
        if runs:
            last = runs[-1][-1]
            gap = (run[0,0]-last[0])/hz
            high = max(last[2],run[0,2]) < net_y*.70
            if gap<=(1.55 if high else .47) and not any(last[0]<c<=run[0,0] for c in cuts):
                runs[-1] = np.concatenate([runs[-1],run])
                continue
        runs.append(run)
    result = []
    for run in runs:
        span = (run[-1,0]-run[0,0])/hz
        if span<.36 or run[:,2].min()>net_y+6 or np.linalg.norm(np.ptp(run[:,1:],axis=0))<58:
            continue
        result.append(dict(first=int(run[0,0]),last=int(run[-1,0]),samples=len(run),
                           peak_y=int(run[:,2].min())))
    return result


def sharp_return(turn, link, f):
    # A low frame rate may sample the wrist only after a fast contact.
    # Require an actual direction reversal and a wrist close to the turn.
    if len(turn['incoming'])<4 or link['gap']>.85 or f['px_s']<500 or f['directness']<.92:
        return False
    p = np.array([turn['x'],turn['y']])
    incoming = p-np.array(turn['incoming'][-4][1:])
    outgoing = np.array(turn['outgoing'][3][1:])-p
    return (np.linalg.norm(incoming)>=12 and np.linalg.norm(outgoing)>=20 and
            np.dot(incoming,outgoing)<-.65*np.linalg.norm(incoming)*np.linalg.norm(outgoing))


def wrist_link(points, turn, hand, width, group=''):
    """Require a visible wrist near the shuttle and motion relative to the torso."""
    contact = np.array([turn['x']*960/width,turn['y']*1.5])
    local = [p for p in points if abs(p['t']-turn['time'])<=.30 and p['observed']]
    matches = []
    for p in local:
        dt = abs(p['t']-turn['time'])
        if dt>.155 or (group and p['group']!=group):
            continue
        row = p['pose']
        other = [q['pose'] for q in local if q['track']==p['track'] and q['k']!=p['k']]
        if not other:
            continue
        for j in {'right':[15],'left':[12]}.get(hand,[12,15]):
            if row[j+2]<.50:
                continue
            gap = np.linalg.norm(row[j:j+2]-contact)/row[3]
            swing = max((np.linalg.norm((r[j:j+2]-r[1:3])-(row[j:j+2]-row[1:3]))/row[3]
                         for r in other if r[j+2]>.45),default=0.)
            if gap<=1.65:
                matches.append((gap+2*dt,p,gap,swing))
    if not matches:
        return None
    matches.sort(key=lambda item:item[0])
    score,p,gap,swing = matches[0]
    if any(q['track']!=p['track'] and rank<score+.3 for rank,q,_,_ in matches):
        return None
    return dict(group=p['group'],track=p['track'],zone=p['zone'],xy=[p['x'],p['y']],
                gap=round(float(gap),2),swing=round(float(swing),2),offset=round(p['t']-turn['time'],3))


def serve_checks(samples, points, rallies, rows, hz, start, hand, width, net_y, cuts):
    """Find one possible low serve at a rally start even without a shuttle turn."""
    if not points or not len(samples):
        return []
    checks = []
    for rally in rallies:
        if any(r['shot']=='Serve' and abs(r['t']-rally['start'])<.9 for r in rows):
            continue
        window = samples[(samples[:,0]>=rally['first']-2) & (samples[:,0]<=rally['first']+1.1*hz)]
        for i,(k,x,y) in enumerate(window):
            if k>rally['first']+.68*hz or y<net_y-4 or y>net_y+55:
                continue
            t = start+k/hz
            after = window[i:i+round(.33*hz)]
            if len(after)<6 or any(k<c<=after[-1,0] for c in cuts):
                continue
            if np.max(np.diff(after[:,0]))>2 or np.max(np.linalg.norm(np.diff(after[:,1:],axis=0),axis=1))>24:
                continue
            if min(after[:,2])>net_y or min(after[:,2])>y-15:
                continue
            # A steady incoming flight suggests a return. A broken track can be
            # a false detection of a different player or a racket change.
            before = samples[(samples[:,0]>=k-.28*hz) & (samples[:,0]<k)]
            if len(before)>=3 and k-before[-1,0]<=2:
                trail = np.vstack([before,[k,x,y]])
                breaks = np.flatnonzero((np.diff(trail[:,0])>2)|
                                        (np.linalg.norm(np.diff(trail[:,1:],axis=0),axis=1)>24))
                trail = trail[breaks[-1]+1:] if len(breaks) else trail
                if len(trail)>3 and np.linalg.norm(np.ptp(trail[:,1:],axis=0))>22:
                    continue
            candidate = dict(time=t,outgoing=after,x=x,y=y)
            motion = flight(candidate,hz)
            if not motion or not motion['reliable'] or motion['directness']<.84 or motion['residual_px']>3:
                continue
            link = wrist_link(points,candidate,hand,width)
            if not link or link['gap']>1 or not link['zone'].endswith('mid'):
                continue
            prior = [p['pose'] for p in points if p['track']==link['track'] and p['observed']
                     and -.6<=p['t']-t<=.08]
            if len(prior)<3:
                continue
            torso = np.array(prior)
            scale = np.median(torso[:,3])
            if np.linalg.norm(np.ptp(torso[:,1:3],axis=0))>.4*scale:
                continue
            contact = np.array([x*960/width,y*1.5])
            if abs(contact[1]-np.median(torso[:,2]))>.86*scale:
                continue
            # A low launch near the player's hands, followed by a shallow arc.
            above = net_y-min(after[:,2])
            variation = 'Low / short' if above<=20 and abs(after[-1,1]-x)>30 else ''
            checks.append(dict(frame=int(k),t=round(float(t),5),source='stationary launch',
                rally=rally['id'],group=link['group'],status='serve check',link=link,flight=motion,
                prior=False,shot='Serve',variation=variation,side='',warning='',reviewed=False,
                reason=['Stationary torso and wrist near launch. Verify the first strike.']))
            break
    return checks


def prioritize(rallies, rows, cuts, net_y):
    """Bundle short gaps within an exchange and retain weak fragments for review."""
    by_frame = {e['frame']:e for e in rows}
    merged = []
    for r in rallies:
        r['evidence'] = sum(bool((by_frame[k]['flight'] or {}).get('reliable')) for k in r['turns'])
        last = merged[-1] if merged else None
        if (last and r['start']-last['end']<=1.2 and not r['possible_serve']
                and min(last['evidence'],r['evidence'])>=1
                and (r['start']-last['end']<=.8 or min(last['evidence'],r['evidence'])>=2)
                and last['evidence']+r['evidence']>=2
                and min(last['peak_y'],r['peak_y'])<.84*net_y
                and not any(last['last']<c<=r['first'] for c in cuts)):
            last.update(last=r['last'],end=r['end'],peak_y=min(last['peak_y'],r['peak_y']),
                        samples=last['samples']+r['samples'],exchange=True,
                        evidence=last['evidence']+r['evidence'])
            last['turns'].extend(r['turns'])
        else:
            merged.append(r)
    for i,r in enumerate(merged,1):
        r['id'] = i
        for k in r['turns']:
            by_frame[k]['rally'] = i
        long_flight = r['end']-r['start']>=2.5 and r['turns']
        r['likely'] = bool(long_flight or r['exchange'] or r['possible_serve'] or (
            r['evidence'] and r['end']-r['start']>=1.35 and r['peak_y']<.85*net_y))
    return merged


def analyze(folder, raw=None, config=None, net_y=160):
    folder = Path(folder)
    meta,turns,events = [json.loads((folder/(key+'.json')).read_text())
                         for key in ('summary','turns','events')]
    events = {r['frame']:r for r in events}
    hz,start = meta['sample_rate'],meta['start']
    with np.load(folder/'scan.npz') as z:
        cuts = z['cuts'].tolist()
        width = int(z['width'])
    with (folder/'shuttle.csv').open() as f:
        samples = np.array([(int(r['sample']),float(r['x_px']),float(r['y_px']))
                            for r in csv.DictReader(f) if r['x_px'] and r['status']!='interpolated'])
    points = []
    if raw is not None:
        matrix, _ = calibrate(config,meta['video'])
        with np.load(raw) as cache:
            if Path(json.loads(str(cache['stamp']))[0]).name!=meta['video']:
                raise ValueError('Pose cache belongs to another video')
            if abs(float(cache['start'])-start)>.001 or abs(int(cache['count'])/float(cache['hz'])-meta['seconds'])>.2:
                raise ValueError('Tracking cache does not match interval')
            points = positions(cache,matrix,[c*float(cache['hz'])/hz for c in cuts])
    rallies = segments(samples,hz,cuts,net_y)
    for k,r in enumerate(rallies,1):
        r.update(id=k,start=round(start+r['first']/hz,3),end=round(start+r['last']/hz,3),turns=[])
    rows = []
    for turn in turns:
        k = turn['frame']
        event = events.get(k)
        auto = event['automatic'] if event else {}
        f = flight(turn,hz)
        group = event.get('footwear','') if event else ''
        warning = event.get('identity_warning','') if event else ''
        rally = next((r for r in rallies if r['first']-.14*hz<=k<=r['last']+.07*hz
                      and not any(min(k,r['first'])<c<=max(k,r['last']) for c in cuts)),None)
        if rally:
            rally['turns'].append(k)
        link = wrist_link(points,turn,meta.get('hand'),width,group)
        status = 'unassigned'
        if warning:
            status = 'identity check'
        elif event:
            status = 'proposal'
        if link and rally and f and f['reliable']:
            if event and not warning and (link['swing']>=.16 or auto.get('shot')=='Serve'):
                status = 'linked'
            elif not event and turn['source'] in ('tracknet','colour') and turn['incoming'] and link['gap']<1.35 and (
                    link['swing']>.38 or sharp_return(turn,link,f)):
                status = 'recovered'
                group = link['group']
        rows.append(dict(frame=k,t=turn['time'],source=turn['source'],
            rally=rally['id'] if rally else None, group=group, status=status,link=link,flight=f,
            prior=bool(event),shot=auto.get('shot',''),variation=auto.get('variation',''),
            side=auto.get('side',''),warning=warning,reviewed=False,
            reason=auto.get('reasons',[])))
    by_frame = {e['frame']:e for e in rows}
    for r in rallies:
        reliable = [by_frame[k] for k in r['turns'] if (by_frame[k]['flight'] or {}).get('reliable')]
        r['exchange'] = len(reliable)>=2 and reliable[-1]['t']-reliable[0]['t']>.23
        r['possible_serve'] = any(e['shot']=='Serve' and e['t']<=r['start']+.55 for e in reliable)
        for e in reliable:
            if e['status'] in ('linked','recovered') and not (
                    r['exchange'] or r['possible_serve'] or r['end']-r['start']>=1.2):
                e['status'] = 'proposal' if e['prior'] else 'unassigned'
                if not e['prior']:
                    e['group'] = ''
    for check in serve_checks(samples,points,rallies,rows,hz,start,meta.get('hand'),width,net_y,cuts):
        rally = rallies[check['rally']-1]
        nearby = [r for r in rows if abs(r['t']-check['t'])<.20]
        if nearby:
            row = min(nearby,key=lambda r: abs(r['t']-check['t']))
            if row['rally']!=rally['id'] or row['warning'] or row['shot'] or row['group'] not in ('',check['group']):
                continue
            # Keep the original turn and review anchor. Record the launch time separately.
            row.update({k:v for k,v in check.items() if k not in ('prior','frame','t','source')})
            row['launch_time'] = check['t']
        else:
            rows.append(check)
            rally['turns'].append(check['frame'])
            rally['turns'].sort()
        rally['possible_serve'] = True
    rows.sort(key=lambda r:r['t'])
    rallies = prioritize(rallies,rows,cuts,net_y)
    return dict(start=start,seconds=meta['seconds'],frames=meta['frames'],video=meta['video'],
                positions=[{k:v for k,v in p.items() if k!='pose'} for p in points],
                rallies=rallies,turns=rows)
