"""Combine visual evidence with contact intervals and court depth when known."""
import argparse
import json
from pathlib import Path

import numpy as np


def train_context(labels,y,context):
    from scipy.ndimage import gaussian_filter
    # Each gap has a 0.1 s bin. Never use the next stroke label or point winner.
    cells=np.full((24,24,3,len(labels)),.0001)
    for row,label in zip(context,y,strict=True):
        a,b,depth=row
        if not 1<=depth<=3:
            continue
        # Unknown intervals are marginalized, not treated as starts or winners.
        p=np.eye(24)[min(23,round(a*10))] if a>0 else np.ones(24)/24
        q=np.eye(24)[min(23,round(b*10))] if b>0 else np.ones(24)/24
        cells[:,:,int(depth)-1,np.searchsorted(labels,label)]+=np.outer(p,q)
    cells=gaussian_filter(cells,(.8,.8,.32,0))
    return cells/cells.sum(axis=(0,1,2),keepdims=True)


def evidence(cells,rows):
    out=[]
    for a,b,d in rows:
        p=cells
        for gap in (a,b):
            p=p[min(23,round(gap*10))] if gap>0 else p.sum(0)
        p=p[int(d)-1] if d else p.sum(0)
        out.append(np.log(.05+.95*p/np.mean(p)))
    return np.array(out)


def quality(labels, y, z):
    from sklearn.metrics import f1_score
    pred=labels[z.argmax(1)]
    return float(.5*(np.mean(pred==y)+f1_score(y,pred,average='macro')))


def select(folder):
    from research.compare_mobile import summarize
    data=np.load(folder/'training.npz')
    labels=np.unique(data['y'])
    cells=train_context(labels,data['y'],data['ctx'])
    v=np.load(folder/'val.npz')
    def blend(split,w):
        return (1-w)*split['base']+w*split['expert']
    weight=max([0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1],key=lambda w:quality(labels,v['y'],blend(v,w)))
    extra=evidence(cells,v['ctx'])
    gamma=max(np.arange(0,1.31,.1),key=lambda g:quality(labels,v['y'],blend(v,weight)+g*extra))
    model=dict(labels=labels.tolist(),weight=weight,gamma=float(gamma),training=int(len(data['y'])))
    np.save(folder/'context.npy',cells)
    (folder/'selection.json').write_text(json.dumps(model,indent=2))
    report={}
    for name in ['val','test']:
        ds=np.load(folder/(name+'.npz'))
        if not set(ds['groups']).isdisjoint(data['groups']):
            raise ValueError('Training overlaps evaluation')
        if name=='test' and not set(ds['groups']).isdisjoint(v['groups']):
            raise ValueError('Validation overlaps evaluation')
        test=(None,ds['y'],ds['groups'])
        pose=blend(ds,weight)
        context=ds['ctx']
        result={}
        for kind,scores in [('active',ds['base']),('expert',ds['expert']),('pose_blend',pose),
                            ('annotated_context',pose+gamma*evidence(cells,context))]:
            result[kind]=summarize(labels,scores,test)
            print(name,kind,len(scores),round(result[kind]['accuracy'],4),round(result[kind]['macro_f1'],4))
        report[name]=result
    (folder/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(model)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    select(parser.parse_args().folder)
