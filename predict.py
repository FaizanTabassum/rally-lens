"""Infer from a pre-segmented, normalized hitter skeleton sequence."""
from pathlib import Path
import numpy as np

def features(pose):
    """One hitter, COCO order, image-plane x/y in bounding-box-diagonal units."""
    joints = np.asarray(pose, dtype=np.float32)[:,5:17]
    good = np.isfinite(joints).all(axis=(1,2)) & (np.ptp(joints[:,:,1], axis=1) > .04)
    if len(joints) < 3 or good.mean() < .6:
        raise ValueError('Insufficient visible pose')
    joints = joints - joints[:,6:8].mean(axis=1, keepdims=True)
    joints = joints.reshape(len(joints), -1)
    query = np.linspace(0,len(joints)-1,12)
    seq = np.stack([np.interp(query, np.flatnonzero(good), col[good]) for col in joints.T])
    return np.concatenate([seq.ravel(),np.diff(seq,axis=1).ravel()]).astype('float32')

def design(x,kind):
    if kind=='dense':return x.reshape(len(x),1,-1)
    if kind=='graph':
        edges=[(0,1),(0,2),(1,3),(2,4),(3,5),(0,6),(1,7),(6,7),(6,8),(7,9),(8,10),(9,11)]
        a=np.zeros((12,12),np.float32)
        for i,j in edges:a[i,j]=a[j,i]=1
        a/=a.sum(1,keepdims=True)
        neighbours=(a@x.reshape(-1,12,2)).reshape(x.shape)
        x=np.concatenate([x,neighbours],axis=2)
    return np.concatenate([x[:,:-2],x[:,1:-1],x[:,2:]],axis=2)

def forward(x,w,b,u,c):
    h=np.maximum(0,x@w+b)
    return h,h.reshape(len(x),-1)@u+c

def stroke_motion(x):
    """Add arm geometry and two-frame motion to hip-centred poses."""
    shoulders, elbows, wrists = x[:,:,:4], x[:,:,4:8], x[:,:,8:12]
    reach = wrists - shoulders
    delta = np.gradient(x[:,:,:12], axis=1)
    def lengths(a):
        return np.hypot(a[:,:,::2], a[:,:,1::2])
    return np.concatenate([x, elbows-shoulders, wrists-elbows, reach,
                           lengths(reach), delta, lengths(delta[:,:,8:])], axis=2)


def stroke_kinematics(x):
    """Arm rotation, reach and footwork in torso units, independent of the crop."""
    joints = x.reshape(*x.shape[:2], 6, 2, 2)
    shoulder, elbow, wrist, hip, knee, ankle = joints.transpose(2, 0, 1, 3, 4)
    span = np.linalg.norm((shoulder - hip).mean(axis=2), axis=-1)
    scale = np.maximum(np.median(span, axis=1), .08)[:, None, None, None]
    upper = (elbow - shoulder) / scale
    fore = (wrist - elbow) / scale
    reach = upper + fore
    velocity = np.gradient(reach, axis=1)
    def unit(vec):
        return vec / np.maximum(np.linalg.norm(vec, axis=-1, keepdims=True), .12)
    a, b = unit(upper), unit(fore)
    angle = np.stack([(a * b).sum(-1), a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]], -1)
    limb = [a, b, angle, reach, velocity, np.gradient(velocity, axis=1),
            (ankle - knee) / scale, np.gradient(ankle / scale, axis=1)]
    return np.concatenate([x] + [v.reshape(*x.shape[:2], -1) for v in limb], axis=2)


def logits(model,x):
    """Match StrokeNet.predict, including folded temporal layers on the phone."""
    if model['kind']=='strokes':
        votes = [logits(member, x) for member in model['models']]
        return (np.average(votes, axis=0, weights=model.get('weights')) + model['bias']) / model.get('temperature', 1.)
    if model.get('kinematics'):
        x = stroke_kinematics(x)
    elif model.get('motion'):
        x = stroke_motion(x)
    a=np.clip((x-model['mean'])/model['scale'],-6,6)
    if model['kind']!='tcn':
        return forward(design(a,model['kind']),*map(np.asarray,model['params']))[1]
    votes=[]
    for member in model['members']:
        h=a
        for w,b in member[:-1]:
            windows=np.concatenate([h[:,:-2],h[:,1:-1],h[:,2:]],axis=2)
            h=np.maximum(0,windows@np.asarray(w)+b)
        w,b=member[-1]
        votes.append(h.reshape(len(h),-1)@np.asarray(w)+b)
    scores = np.mean(votes,axis=0)
    if 'families' in model:
        # Sum subtype probabilities before averaging with the twelve-family models.
        return np.stack([np.logaddexp.reduce(scores[:, group], axis=1)
                         for group in model['families']], axis=1)
    return scores


def probabilities(features, path):
    with np.load(path,allow_pickle=False) as weights:
        z=np.clip((features-weights['mean'])/weights['scale'],-8,8)
        layers=sum(name.startswith('w') for name in weights.files)
        for i in range(layers):
            z=z@weights[f'w{i}']+weights[f'b{i}']
            if i+1<layers: z=np.maximum(0,z)
        if z.shape[-1]==1:
            z = np.column_stack((np.zeros(len(z)),z.ravel()))
        scores = np.exp(z-z.max(axis=1,keepdims=True))
        return weights['labels'], scores/scores.sum(axis=1,keepdims=True)


def classify(features, path):
    labels, scores = probabilities(features,path)
    return labels[scores.argmax(axis=1)]

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('joints',type=Path)
    p.add_argument('--player',choices=('top','bottom'),required=True)
    args=p.parse_args()
    a=np.load(args.joints,allow_pickle=False)[:,int(args.player=='bottom')]
    for target in ('stroke','backhand'):
        print(target,classify(features(a)[None],Path(__file__).parent/'artifacts'/f'{target}.npz')[0])


def pose_windows(poses, frame, fps):
    """Vote across three contact windows and flag conflicts with projected flight."""
    order = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
    half = round(.5 * fps)
    shift = max(1, round(.08 * fps))
    vectors = []
    for center in (frame-shift, frame, frame+shift):
        if center < half or center+half >= len(poses):
            continue
        sequence = np.full((2*half+1, 17, 2), np.nan)
        for j, pose in enumerate(poses[center-half:center+half+1]):
            if pose is None:
                continue
            visible = pose[pose[:, 2] > .5, :2]
            if len(visible) < 10:
                continue
            size = np.linalg.norm(np.ptp(visible, axis=0))
            if size > 0:
                sequence[j] = pose[order, :2] / size
        try:
            vectors.append(features(sequence))
        except ValueError:
            continue
    return vectors


def stroke_at(poses, positions, frame, fps):
    vectors = pose_windows(poses, frame, fps)
    if len(vectors) < 2:
        return 'Uncertain', 'insufficient pose'
    votes = classify(np.stack(vectors), Path(__file__).parent / 'artifacts/stroke.npz')
    labels, counts = np.unique(votes, return_counts=True)
    winner = str(labels[counts.argmax()])
    if counts.max() < 2:
        return 'Uncertain', 'split votes: ' + ', '.join(votes)
    # Use image-plane displacement only as a consistency check for low returns.
    pose = poses[frame]
    if pose is None or frame not in positions:
        return winner + '?', 'missing contact geometry'
    shoulders = pose[11:13, :2].mean(axis=0)
    torso = np.linalg.norm(shoulders - pose[23:25, :2].mean(axis=0))
    flight = [positions[i] for i in range(frame, frame+round(.25*fps)+1) if i in positions]
    if torso < 5 or len(flight) < 4:
        return winner + '?', 'short flight'
    rise = (flight[0][1] - np.median(np.asarray(flight)[-3:, 1])) / torso
    low = flight[0][1] > shoulders[1] + .2*torso
    detail = f'votes {list(map(str, votes))}, rise {rise:.2f}, low {low}'
    if low and rise > 1 and winner in ('lift', 'block', 'net shot', 'push'):
        return 'Lift', detail
    if low and winner in ('smash', 'clear', 'drop'):
        return 'Uncertain', detail
    if winner == "lift" and rise < 1:
        return "Lift?", detail
    return winner.capitalize(), detail


def describe_hit(poses, positions, frame, fps):
    """Estimate type and backhand flag independently after event selection."""
    stroke, detail = stroke_at(poses, positions, frame, fps)
    stroke = stroke.rstrip('?').capitalize()
    if 'serve' in stroke.lower() or stroke == 'Uncertain':
        stroke = 'Unknown'
    vectors = pose_windows(poses, frame, fps)
    hand = 'Unknown'
    if len(vectors) >= 2:
        votes = classify(np.stack(vectors), Path(__file__).parent/'artifacts/backhand.npz')
        if all(v == 'backhand' for v in votes):
            hand = 'Backhand'
    if stroke == 'Unknown' and len(vectors)>=2:
        raised = overhead_motion(poses,frame,fps)
        # Retry split votes only. Preserve geometry vetoes and serve conflicts.
        if detail.startswith('split votes:'):
            candidate = extended_vote(poses,frame,fps)
            if candidate in ('Smash','Clear','Drop'):
                if raised and frame in positions and poses[frame] is not None and (
                        positions[frame][1] < poses[frame][11:13,1].mean()):
                    stroke = candidate
            elif not raised:
                stroke = candidate
        if stroke == 'Unknown' and raised:
            stroke = 'Overhead'
    return stroke, hand


def overhead_motion(poses, frame, fps):
    """Require sustained, visible elbow and wrist elevation on the same arm."""
    radius = round(.24*fps)
    window = poses[max(0,frame-radius):frame+radius+1]
    for shoulder in (11,12):
        raised = 0
        for q in window:
            elbow,wrist,hip = shoulder+2,shoulder+4,shoulder+12
            if q is None or min(q[[shoulder,elbow,wrist,hip],2]) < .4:
                continue
            scale = np.linalg.norm(q[shoulder,:2]-q[hip,:2])
            y = q[shoulder,1]
            if scale > 10 and y-q[wrist,1] > .35*scale and y-q[elbow,1] > -.15*scale:
                raised += 1
        if raised >= max(2,round(.08*fps)):
            return True
    return False


def extended_vote(poses, frame, fps):
    """Use distinct time offsets, never count overlapping model votes twice."""
    step = max(1,round(.08*fps))
    windows = [pose_windows(poses,frame+k*step,fps) for k in range(-3,4)]
    vectors = [w[1] for w in windows if len(w)==3]
    if len(vectors)<5:
        return 'Unknown'
    votes = classify(np.stack(vectors), Path(__file__).parent/'artifacts/stroke.npz')
    labels,counts = np.unique(votes,return_counts=True)
    label = str(labels[counts.argmax()])
    if counts.max() < 4 or 'serve' in label:
        return 'Unknown'
    return label.capitalize()


def overhead_evidence(poses, positions, frame, fps):
    """Refine the swing center and check for a coherent post-swing flight."""
    candidates = []
    step = max(1, round(.04*fps))
    for i in range(max(step,frame-round(.15*fps)),
                   min(len(poses)-step,frame+round(.5*fps)+1)):
        q = poses[i]
        if q is None:
            continue
        for s in (11,12):
            arm = [poses[j] for j in (i-step,i,i+step)]
            if any(a is None or min(a[[s,s+4],2]) < .4 for a in arm):
                continue
            scale = np.linalg.norm(q[s,:2]-q[s+12,:2])
            if scale < 10 or min(q[[s+2,s+12],2]) < .4:
                continue
            height = (q[s,1]-q[s+4,1])/scale
            if height < .35 or q[s+2,1] > q[s,1]+.15*scale:
                continue
            offsets = np.array([a[s+4,:2]-a[s,:2] for a in arm])
            accel = np.linalg.norm(np.diff(offsets,n=2,axis=0))/scale*(fps/step)**2
            candidates.append((-q[s+4,1],i,height,accel))
    if not candidates:
        return None
    _,center,height,accel = max(candidates)
    size = max(4,round(.16*fps))
    for j in range(center,center+round(.2*fps)+1):
        if not all(k in positions for k in range(j,j+size)):
            continue
        path = np.asarray([positions[k] for k in range(j,j+size)],dtype=float)
        delta = np.diff(path,axis=0)
        length = np.linalg.norm(delta,axis=1)
        if length.max()>3*np.median(length)+2 or np.linalg.norm(path[-1]-path[0]) < .8*length.sum():
            continue
        dy = path[-1,1]-path[0,1]
        if abs(dy) > 4:
            return center,height,accel,('down' if dy>0 else 'up')
    return center,height,accel,'unknown'


def overhead_votes(vectors):
    import json
    from motion import augment
    root = Path(__file__).parent/'artifacts'
    weight = json.loads((root/'blend.json').read_text())['motion_weight']
    labels, base = probabilities(vectors,root/'overhead.npz')
    other, dynamics = probabilities(augment(vectors),root/'motion.npz')
    if not np.array_equal(labels,other) or not 0 <= weight <= 1:
        raise ValueError('Incompatible overhead models')
    return labels[((1-weight)*base + weight*dynamics).argmax(axis=1)]


def overhead_prediction(poses, positions, frame, fps):
    evidence = overhead_evidence(poses,positions,frame,fps)
    if evidence is None:
        return 'Overhead', None
    center,height,accel,direction = evidence
    vectors = pose_windows(poses,center,fps)
    if len(vectors)<2 or direction=='unknown':
        return 'Overhead', evidence
    votes = overhead_votes(np.stack(vectors))
    # Flight is a consistency check, not a calibrated measurement of speed.
    labels,counts = np.unique(votes,return_counts=True)
    choice = str(labels[counts.argmax()])
    if counts.max()<2 or (choice=='clear') != (direction=='up'):
        return 'Overhead', evidence
    prefix = 'Possible ' if len(labels)>1 else ''
    return prefix+choice.capitalize(), evidence
