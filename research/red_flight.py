"""Flight and player context for the fixed-view red-shoe profile."""
import numpy as np

from research.far_contacts import inputs
from research.red_model import PROFILE, classify, dump, matches, scorable, select
from research.red_profile import extract as original_extract
from research.vision_scan import frames


def arc(path,k,hz,direction):
    """Stop at reversals and gaps. Candidates around cuts are removed upstream."""
    step=np.arange(round(hz*.72)+1)
    ids=k+direction*step
    ids=ids[(ids>=0)&(ids<len(path))]
    ids=ids[np.isfinite(path[ids,0])]
    if not len(ids) or abs(k-ids[0])>2:
        return np.zeros((1,3))
    pts=path[ids]
    for j in range(1,len(ids)):
        span=abs(ids[j]-ids[j-1])
        if span>3 or np.linalg.norm(pts[j]-pts[j-1])>65*span:
            ids=ids[:j]
            break
        if j>=5:
            a=pts[j-1]-pts[j-4]
            b=pts[j]-pts[j-1]
            if np.linalg.norm(a)>12 and np.linalg.norm(b)>3 and a@b<0:
                ids=ids[:j]
                break
    return np.column_stack([abs(ids-k)/hz,path[ids]-path[ids[0]]])


def describe(row,pick,tr,path,hz):
    k=row['frame']
    point=np.array([pick['x'],pick['y']])
    body=tr[k,4:6]/1.5
    scale=tr[k,6]/1.5
    left=tr[max(0,k-13):k+1]
    around=tr[max(0,k-8):k+9]
    right=tr[k:k+14]
    after=arc(path,k,hz,1)
    before=arc(path,k,hz,-1)
    def vel(a):
        b=a[(a[:,0]>.03)&(a[:,0]<.19)]
        if not len(b):return np.zeros(2)
        return np.median(b[:,1:]/b[:,0,None],axis=0)
    vx,vy=vel(after)
    ix,iy=-vel(before)
    angle=vy/max(1,np.hypot(vx,vy))
    rise=-after[:,2].min()
    fall=after[:,2].max()
    dx=after[-1,1]
    def activity(part):
        return np.nanmean(part[:,8])
    def span(part):
        return np.linalg.norm(np.nanmax(part[:,4:6],axis=0)-np.nanmin(part[:,4:6],axis=0))/(scale*1.5)
    def flight(a):
        return np.linalg.norm(np.ptp(a[:,1:],axis=0))
    def nearby_flight(a):
        good=a[np.isfinite(a[:,0])]
        return np.ptp(good[:,0]) if len(good)>=2 else 0.
    prior=path[max(0,k-round(1.1*hz)):max(0,k-6)]
    following=path[k+6:k+round(1.1*hz)]
    # A release approaches from a hand a short distance above the contact.
    incoming=np.asarray(pick['incoming'],float)
    drift=drop=0.
    if len(incoming)>1:
        drift,drop=point-incoming[max(0,len(incoming)-9),1:3]
    release=bool(row['release'] or (len(incoming)>=5 and 8<drop<33 and -21<drift<5
                    and -.2> (point[0]-body[0])/scale >-2.45 and .32< -row['contact_height']<1.7
                    and span(left)<.8 and vy<-55 and rise>23))
    return dict(height=row['contact_height'],offset=(point[0]-body[0])/scale,y=point[1],
                motion_pre=activity(left),motion_post=activity(right),
                body_move=span(around),body_pre=span(left),shoe_support=np.mean(around[:,9]==1),
                blue=np.nanmedian(around[:,7]),feet_y=tr[k,1]/1.5,
                launch=float(release),vx=vx,vy=vy,speed=np.hypot(vx,vy),slope=angle,
                vx_in=ix,vy_in=iy,impulse=np.hypot(vx-ix,vy-iy),
                rise=rise,fall=fall,apex=point[1]-rise,travel=dx,
                duration=after[-1,0],span=flight(after),arrival=flight(before),
                prior=nearby_flight(prior),following=nearby_flight(following),
                depth=row['context'][2],gap=row['context'][1])


def jersey_area(images,x,y,scale):
    """Light green shirt area around a possible overlapping overhead in this view."""
    if not len(images):
        return 0.
    # Input is the far end of the 960x540 view, cropped to the player band.
    yy,xx=np.ogrid[:180,:570]
    region=((yy-y)**2+(xx-x)**2<(2.4*scale)**2)&(yy<y+.8*scale)
    b,g,r=np.moveaxis(np.asarray(images)[:,region].astype('i2'),-1,0)
    mask=(g-b>5)&(g-r>1)&(g>75)&(g<200)
    return float(mask.sum()/(len(images)*scale**2))


def augment(rows,tracking,movie=None):
    meta,tr,path,_,picks=tracking
    for row,pick in zip(rows,picks,strict=True):
        if row['frame']!=pick['frame']:raise ValueError('Misaligned shuttle and player')
        row['flight']={k:round(float(v),5) for k,v in describe(
            row,pick,tr,path,meta['sample_rate']).items()}
        k=row['frame']
        scale=tr[k,6]
        foot_rise=np.nanmax(tr[max(0,k-7):k+8,1])-tr[k,1]
        row['jump']=bool(foot_rise>.4*scale)
        row['overlap']=False
        if (movie is not None and row['flight']['height']>1.45
                and not row['features']['aligned'] and foot_rise<.1*scale):
            views=[im[180:360,390:] for im in frames(movie,max(0,row['t']-.085),.175,24,960,height=540)]
            area=jersey_area(views,1.5*pick['x']-390,tr[k,5]-180,scale)
            row['overlap']=area>.08


def extract(work,folder,cfg,poses,movie):
    rows,_=original_extract(work,folder,cfg,poses)
    augment(rows,inputs(folder,work/'red'/(folder.name+'.npz')),movie)
    return rows


def examples(data,refs):
    for key,ref in refs.items():
        rows=scorable(data[key],ref)
        labels={j:ref['marks'][i][1] for i,j in matches(ref['marks'],rows)}
        for i,row in enumerate(rows):
            yield row,labels.get(i)


def vector(row,keys):
    f={**row['features'],**row['flight']}
    return np.array([f[k] for k in keys],dtype='f')


def forest(rows,targets,keys,contact=False):
    """Export just the splits and leaf distributions for the offline app."""
    from sklearn.ensemble import ExtraTreesClassifier
    x=np.array([vector(r,keys) for r in rows])
    if not np.isfinite(x).all():
        raise ValueError('Invalid training feature')
    fit=ExtraTreesClassifier(n_estimators=100,random_state=5,min_samples_leaf=2 if contact else 1,
                             class_weight='balanced' if contact else None).fit(x,targets)
    trees=[]
    for est in fit.estimators_:
        t=est.tree_
        nodes=[]
        for i in range(t.node_count):
            if t.children_left[i]<0:
                p=t.value[i,0]
                nodes.append([-1,(p/p.sum()).tolist()])
            else:
                nodes.append([int(t.feature[i]),float(t.threshold[i]),int(t.children_left[i]),int(t.children_right[i])])
        trees.append(nodes)
    return dict(keys=keys,classes=fit.classes_.tolist(),trees=trees)


def vote(row,model):
    x=vector(row,model['keys'])
    if not np.isfinite(x).all():
        raise ValueError('Invalid prediction feature')
    total=np.zeros(len(model['classes']))
    for tree in model['trees']:
        node=tree[0]
        while node[0]>=0:
            idx,threshold,left,right=node
            node=tree[left if float(x[idx])<=threshold else right]
        total+=node[1]
    return dict(zip(model['classes'],(total/len(model['trees'])).tolist(),strict=True))


def train(data,refs):
    samples=list(examples(data,refs))
    rows,y=zip(*samples)
    shots,labels=zip(*[(r,l) for r,l in samples if l])
    keys=list(rows[0]['features'])+list(rows[0]['flight'])
    shot_keys='height y launch vx vy speed slope rise fall apex travel duration arrival depth'.split()
    return dict(profile=PROFILE,version=6,threshold=.5,clips=list(refs),
                positives=len(shots),negatives=len(rows)-len(shots),
                contact=forest(rows,[int(l is not None) for l in y],keys,True),
                family=forest(shots,labels,shot_keys))


def contact_score(row,model):
    p=vote(row,model['contact'])[1]
    f=row['flight']
    # A clean service action needs both a release and a quiet setup.
    if f['launch'] and f['rise']>30:
        if max(f['body_move'],f['body_pre'])<.25 and f['shoe_support']>.8:
            p=.55+.45*p
        elif f['body_move']>.35 and f['arrival']<40:
            p*=.5
    # A rapid jump can lose the wrist for the entire contact window. For
    # lunges require both wrist agreement and a sharp outgoing flight.
    pose=row['features']
    if row['jump'] and f['height']>1.45 and f['speed']>300 and f['arrival']>40:
        p+=.35*(1-p)
    elif (not f['launch'] and f['height']<.25 and f['rise']>35 and f['impulse']>400
          and pose['wrist']<1.5 and pose['swing']>.14 and f['body_move']>.3
          and (f['arrival']>40 or pose['approach']<10)):
        p+=.4*(1-p)
    if row['overlap']:
        p*=.45
    return round(p,5)


def trajectory(f):
    """Family prior for this camera. Distances refer to the 640x360 shuttle map."""
    if f['launch'] and max(f['body_move'],f['body_pre'])<.35:
        return 'Serve','still setup and release'
    if f['duration']<.10 and f['speed']<400:
        return None,'short track'
    if f['height']>=1.5 or f['y']<142:
        if f['rise']>40 or (f['apex']<95 and f['vy']<-150):
            return 'Clear','high rising overhead'
        if f['speed']>450 or f['vy']>90:
            return 'Smash','fast or steep overhead'
        if f['vy']>35 and f['feet_y']>220:
            return 'Net Kill','forward position and downward tap'
        return 'Drop','slower overhead with limited rise'
    if f['vx']<-480 and abs(f['slope'])<.48:
        return 'Drive','fast flat return'
    if f['height']<0 or f['y']>172:
        if f['apex']>=150:
            return 'Net Shot','low arc close to tape'
        if f['rise']>30:
            return 'Lift','low contact and rising arc'
        return None,'low contact'
    if f['apex']>=132 and f['speed']<300:
        return 'Net Shot','short arc at tape height'
    if f['rise']<40 and f['speed']<420:
        return 'Push','short body-height return'
    return 'Drive','body-height exchange'


def family(row,model):
    scores=vote(row,model['family'])
    cue,why=trajectory(row['flight'])
    # Keep the original pose votes separate in the output for manual review.
    for label,p in row['top']:
        name='Serve' if label.endswith('serve') else label.title()
        scores[name]=scores.get(name,0.)+.25*p
    if cue:
        scores[cue]=scores.get(cue,0.)+.6
    best=max(scores,key=scores.get)
    basis=why if best==cue else 'personal flight and pose votes'
    if scores[best]<.35:
        return 'Uncertain','weak or missing track'
    return best,basis


def infer(rows,model,base,fit):
    for r in rows:
        r['score']=contact_score(r,model)
    kept=select(rows,model['threshold'])
    classify(kept,base,fit)
    for r in kept:
        r['shot'],r['basis']=family(r,model)
        r['review_only']=True
    return [dump(r) for r in kept]
