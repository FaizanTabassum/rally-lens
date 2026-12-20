"""Track shoe groups over short occlusions and map feet to a fixed badminton court."""
from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np


def transform(points, matrix):
    return cv2.perspectiveTransform(np.array(points, dtype=float).reshape(-1,1,2),matrix)[:,0]


def calibrate(config, video):
    if config['video'] != video or config['reference_size'] != [960,540]:
        raise ValueError('Use the calibration for this recording at 960 by 540')
    data = np.asarray(config['floor_xy_m_to_image_xy_px'],float)
    if data.ndim != 2 or data.shape[1] != 4 or len(data)<4 or not np.isfinite(data).all():
        raise ValueError('Provide at least four finite court intersections')
    world, image = data[:,:2],data[:,2:]
    matrix = cv2.findHomography(world,image,0)[0]
    if matrix is None or not np.isfinite(matrix).all() or np.linalg.cond(matrix)>1e8:
        raise ValueError('Degenerate court')
    err = np.linalg.norm(transform(world,matrix)-image,axis=1)
    if err.max()>8:
        raise ValueError('Check court intersections')
    return np.linalg.inv(matrix),float(np.sqrt(np.mean(err**2)))


def overlay(image, inverse):
    if image.shape[:2] != (540,960):
        raise ValueError('Use a 960 by 540 reference frame')
    result = image.copy()
    for axis,values in enumerate(([0,.46,3.05,5.64,6.1],[0,.76,4.72,6.7,8.68,12.64,13.4])):
        for value in values:
            ends = [(0,4.72),(8.68,13.4)] if axis==0 and value==3.05 else [(0,[13.4,6.1][axis])]
            for a,b in ends:
                pts = [(value,a),(value,b)] if not axis else [(a,value),(b,value)]
                line = np.rint(transform(pts,np.linalg.inv(inverse))).astype(int)
                cv2.line(result,*line,(0,190,255) if axis and value==6.7 else (255,224,30),2,cv2.LINE_AA)
    return cv2.addWeighted(result,.72,image,.28,0)


def classify(row):
    """A weak colour match may continue an existing track but cannot start one."""
    b,g,r,red,light = row[4:9]
    if red>=.1 and b>=38 and max(g,r)<=.75*b and abs(g-r)<.1*b:
        if b-r<14 or b-g<12:
            return False, 'red'
    if r>83 or b<38 or b-g<12 or b-r<14 or g-r>.34*(b-r):
        return None
    strong = b>=48 and b-g>=16 and b-r>=21 and r<=76
    shoe = 'red' if red>=.06 else 'light' if red<.02 and light>=.12 else ''
    return strong, shoe


@dataclass
class Track:
    entries: list = field(default_factory=list)
    votes: Counter = field(default_factory=Counter)

    def identity(self):
        if not self.votes:
            return ''
        label, n = self.votes.most_common(1)[0]
        return label if n>=3 and n>=.80*sum(self.votes.values()) else ''

    def distance(self, row, shoe, hz):
        last = self.entries[-1]
        elapsed = (row[0]-last[0])/hz
        if elapsed<=0 or elapsed>.68 or not .58<row[3]/last[3]<1.65:
            return np.inf
        if shoe and self.identity() and shoe!=self.identity():
            return np.inf
        # Compare the torso against a bounded velocity prediction in image space.
        predicted = last[1:3].copy()
        if len(self.entries)>1:
            prev = self.entries[-2]
            velocity = (last[1:3]-prev[1:3])*hz/(last[0]-prev[0])
            predicted += velocity*min(.21,elapsed)
        cost = np.linalg.norm(predicted-row[1:3])/last[3]
        return cost if cost < .72+4*elapsed else np.inf


def tracks(rows, hz, cuts=()):
    """One detection per track and one track per detection. Never bridge a cut."""
    active, done = [], []
    for k in np.unique(rows[:,0]):
        batch = []
        for row in rows[rows[:,0]==k]:
            match = classify(row)
            if match is not None:
                batch.append((row,*match))
        active = [t for t in active if (k-t.entries[-1][0])/hz<=.68
                  and not any(t.entries[-1][0]<c<=k for c in cuts)]
        options = [(t.distance(row,shoe,hz),i,j) for i,t in enumerate(active)
                   for j,(row,_,shoe) in enumerate(batch)]
        assigned, used = {}, set()
        for cost,i,j in sorted(options):
            if np.isfinite(cost) and i not in used and j not in assigned:
                assigned[j] = active[i]
                used.add(i)
        for j,(row,strong,shoe) in enumerate(batch):
            if j in assigned:
                track = assigned[j]
            elif strong:
                track = Track()
                active.append(track)
                done.append(track)
            else:
                continue
            track.entries.append(row)
            if shoe:
                track.votes[shoe] += 1
    return [t for t in done if t.identity() and len(t.entries)>=max(3,round(.8*hz))]


def zone(x,y):
    # Left and right are from the camera's perspective, including on the far side.
    lateral = 'left' if x<2.03 else 'right' if x>4.07 else 'centre'
    d = abs(y-6.7)
    depth = 'front' if d<1.98 else 'mid' if d<4.5 else 'rear'
    return ('near' if y>6.7 else 'far')+' '+lateral+' '+depth


def positions(cache, calibration, cuts):
    hz, start = float(cache['hz']),float(cache['start'])
    result = []
    for ident,track in enumerate(tracks(cache['rows'],hz,cuts),1):
        label = track.identity()
        points = np.array(track.entries)
        floor = transform(points[:,9:11],calibration)
        for i,(row,xy) in enumerate(zip(points,floor,strict=True)):
            # The floor projection is approximate during lunges and jumps.
            if not (-1.1<=xy[0]<=7.2 and -1.5<=xy[1]<=14.9):
                continue
            links = [0]
            gap = 0
            if i>0 and points[i-1,11]==2 and row[11]==2 and np.linalg.norm(floor[i-1]-xy)<2:
                gap = int(row[0]-points[i-1,0])
                links = range(1,gap+1)
            for offset in links:
                observed = not offset or offset==gap
                pos = xy if observed else floor[i-1]+(xy-floor[i-1])*offset/gap
                k = int(row[0]) if observed else int(points[i-1,0])+offset
                result.append(dict(k=k,t=round(start+k/hz,4),track=ident,group=label,
                    x=round(float(pos[0]),2),y=round(float(pos[1]),2),zone=zone(*pos),
                    observed=observed,feet=int(row[11]) if observed else 0,
                    pose=row if observed else None))
    return sorted(result,key=lambda a:a['t'])
