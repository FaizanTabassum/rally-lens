"""Local wrist samples and a small, portable, class-balanced ridge classifier."""
import numpy as np
from collections import Counter

SHOTS = ['Hit','Smash','Clear','Drop','Lift','Drive','Net shot','Push','Block','Net kill','Serve','Pickup','No hit']
VIEWS = ['Rear','Front','Side','Diagonal','Unknown']


def vector(samples, t, hand):
    """Five frames ending at the annotated swing. Mirror left-hand samples."""
    values = []
    s = 12 if hand=='Right' else 11
    for target in np.linspace(t-.4,t,5):
        if not samples:
            return None
        stamp,q = min(samples,key=lambda pair:abs(pair[0]-target))
        if abs(stamp-target)>.085 or q is None:
            return None
        if not np.isfinite(q[[11,12,23,24,s+2,s+4]]).all() or min(q[[11,12,23,24,s+2,s+4],2])<.4:
            return None
        size = np.linalg.norm(q[11:13,:2].mean(0)-q[23:25,:2].mean(0))
        if size<2:
            return None
        for k in (s+2,s+4):
            x,y = (q[k,:2]-q[s,:2])/size
            values.extend([x if s==12 else -x,y])
    return np.clip(values,-4,4).round(5).tolist()


def fit(rows,version):
    support=Counter(r['shot'] for r in rows if r.get('x') is not None)
    labels=sorted(k for k,n in support.items() if n>=3)
    if len(labels)<2:
        return None
    use=[r for r in rows if r.get('x') is not None and r['shot'] in labels]
    x=np.array([r['x'] for r in use])
    y=np.array([labels.index(r['shot']) for r in use])
    mean=x.mean(0)
    scale=np.maximum(.15,x.std(0))
    a=np.column_stack(((x-mean)/scale,np.ones(len(x))))
    weights=np.array([len(x)/len(labels)/support[r['shot']] for r in use])
    gram=a.T*weights
    beta=np.linalg.solve(gram@a+np.diag([4.0]*20+[.001]),gram@np.eye(len(labels))[y])
    return dict(schema=1,version=version,labels=labels,mean=mean.tolist(),scale=scale.tolist(),
                coefficients=beta.T.tolist(),examples=len(use),sources=len(set(r['source'] for r in use)))


def sample_file(path,t,player,hand,task):
    import cv2
    from pathlib import Path
    cache=path.with_suffix('.npz')
    if cache.exists() and player=='Near':
        with np.load(cache,allow_pickle=False) as data:
            fps=float(data['fps'])
            poses=data['poses']
        return vector([(i/fps,poses[i]) for i in range(max(0,int((t-.55)*fps)),min(len(poses),int((t+.1)*fps)+1))],t,hand)
    if not Path(task).exists():
        return None
    import mediapipe as mp
    opts=mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(task)),num_poses=4)
    cap=cv2.VideoCapture(str(path))
    samples=[]
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        if fps<=0 or t<.4:
            return None
        with mp.tasks.vision.PoseLandmarker.create_from_options(opts) as detector:
            for j in np.linspace(t-.4,t,5):
                cap.set(cv2.CAP_PROP_POS_FRAMES,round(j*fps))
                ok,frame=cap.read()
                if not ok:
                    return None
                h,w=frame.shape[:2]
                rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                people=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)).pose_landmarks
                people=[p for p in people if min(p[11].visibility,p[12].visibility)>.4]
                people.sort(key=lambda p:abs(p[23].y-p[11].y),reverse=True)
                if not people or (player=='Far' and len(people)<2):
                    return None
                pair=people[:2]
                pair.sort(key=lambda p:p[23].y,reverse=True)
                k={'Near':0,'Far':-1,'Left':0,'Right':-1}[player]
                if player in ('Left','Right'):
                    if len(pair)<2:
                        return None
                    pair.sort(key=lambda p:p[23].x)
                samples.append((j,np.array([(p.x*w,p.y*h,p.visibility) for p in pair[k]])))
    finally:
        cap.release()
    return vector(samples,t,hand)
