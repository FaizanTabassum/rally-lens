"""Combine independent wrist associations and the far-side model for local review."""
import argparse
import json
from pathlib import Path

import numpy as np

from research.rally_segments import analyze
from research.red_model import classify, dump, matches, predict, samples, save, scorable, select


def original(e):
    return e['group']=='red' and ((e['prior'] and not e['warning']) or
                                  e['status'] in ('linked','recovered','serve check'))


def accept(r,old,threshold):
    """Require stronger corroboration to add a previously unassigned turn."""
    f=r['features']
    if not f['reliable'] or r['out_of_reach']:
        return False
    if old and old['group']=='light' and old['status'] in ('linked','recovered'):
        return False
    linked=old is not None and original(old)
    if r['release']:
        # A short toss back to the server can also follow a long pause.
        return bool(r['score']>=threshold and f['compact_release'] and
                    (r['source']=='tracknet' or r['context'][1]>0))
    if linked and r['score']>=.30:
        return True
    if r['score']<threshold or not f['neighbour']:
        return False
    if r['pose_offset'] is None:
        # A temporarily hidden player may still have a clear rising overhead.
        return r['contact_height']>1.4 and r['vertical_px']<-45 and f['motion']>.08
    if r['pose_offset']>.35 or f['wrist']>1.55:
        return False
    return f['swing']>=.27 or (f['swing']>=.14 and f['wide']>=1.35 and f['strong'])


def run(work,folder,config,model,base):
    k=folder.name
    data=analyze(folder,work/'poses'/(k+'.npz'),config)
    previous={e['frame']:e for e in data['turns']}
    rows=samples(folder,work,config)
    predict(rows,model)
    with np.load(work/'crops'/(k+'.npz')) as poses,np.load(work/'red'/(k+'.npz')) as track:
        raw=track['raw']
        for r,p in zip(rows,poses['pose'],strict=True):
            idx=r['frame']+2*np.arange(-3,4)
            v=(idx>=0)&(idx<len(raw))
            torso=p[7:14,[11,12,23,24],:2].mean(1)[v]*1.5
            ref=raw[idx[v]]
            errors=np.linalg.norm(torso-ref[:,4:6],axis=1)/ref[:,6]
            ok=errors[np.isfinite(errors)]
            r['pose_offset']=round(float(np.median(ok)),4) if len(ok)>=2 else None
            r['accepted']=bool(accept(r,previous.get(r['frame']),model['threshold']))
    kept=select([r for r in rows if r['accepted']],0.)
    classify(kept,base,work/'fit')
    for r in kept:
        if (r['shot']=='Uncertain' and r['contact_height']<-.20 and
                r['vertical_px']<-32 and r['features']['approach']>=30):
            r.update(shot='Lift',basis='low return and rising flight')
        r['review_only']=True
    result=dict(clip=k,start=data['start'],seconds=data['seconds'],
                previous=[{j:e[j] for j in ('frame','t','shot')} for e in data['turns'] if original(e)],
                proposals=[dump(e) for e in kept],
                rejected=[dump(e) for e in rows if not e['accepted']])
    return result


def check_interval(start,seconds,model,hz):
    # Both duration fields are sample count / rate. Adjacent requested
    # intervals can differ by part of a frame after ffmpeg clock rounding.
    if any(min(b,start+seconds)-1/hz>=max(a,start)-1e-6 for a,b in model['intervals']):
        raise ValueError('Evaluation overlaps a contact training interval')


def compare(rows,ref):
    events=scorable(rows,ref)
    refs=ref['marks']
    ids=matches(refs,events)
    by_mark=dict(ids)
    found={j for i,j in ids}
    detail=[]
    for i,(t,kind) in enumerate(refs):
        e=events[by_mark[i]] if i in by_mark else None
        detail.append(dict(t=t,expected=kind,event=e))
    extras=[r for j,r in enumerate(events) if j not in found]
    typed=[r for r in detail if r['expected'] not in ('Overhead','Hit')]
    correct=sum(bool(r['event'] and r['event']['shot']==r['expected']) for r in typed)
    return dict(marked=len(refs),proposed=len(events),matched=len(ids),ignored=len(rows)-len(events),
                typed=len(typed),correct=correct,details=detail,extra=extras)


def aggregate(results):
    total={k:sum(r[k] for r in results) for k in ('marked','proposed','matched','typed','correct','ignored')}
    a,b,c=(total[k] for k in ('matched','proposed','marked'))
    total.update(precision=a/b if b else 0,recall=a/c if c else 0,
                 f1=2*a/(b+c) if b+c else 0,false_positives=b-a,missed=c-a)
    return total


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('court',type=Path)
    parser.add_argument('clips',nargs='+')
    parser.add_argument('--references',nargs='+',type=Path)
    parser.add_argument('--base',type=Path,default=Path('data/strokes/current.json'))
    parser.add_argument('--name',default='evaluation')
    a=parser.parse_args()
    work=a.work
    save_to=work/'review'
    save_to.mkdir(parents=True,exist_ok=True)
    config=json.loads(a.court.read_text())
    base=json.loads(a.base.read_text())
    model=json.loads((work/'fit'/'red.json').read_text())
    results={}
    for k in a.clips:
        report=run(work,work/'raw'/k,config,model,base)
        save(save_to/(k+'.json'),report)
        results[k]=report
    if not a.references:
        return
    refs={}
    for path in a.references:
        refs.update(json.loads(path.read_text()))
    if refs.keys()!=results.keys():
        raise ValueError('Supply exactly one reference per clip')
    out={}
    for k,r in results.items():
        with np.load(work/'red'/(k+'.npz')) as cache:
            check_interval(r['start'],r['seconds'],model,float(cache['hz']))
        out[k]={key:compare(r[key],refs[k]) for key in ('previous','proposals')}
    summary={key:aggregate([r[key] for r in out.values()]) for key in ('previous','proposals')}
    save(work/(a.name+'.json'),dict(scores=summary,clips=out))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
