"""Relative arm motion from the 12 resampled COCO poses used in predict.features."""
import numpy as np


def augment(x):
    x = np.asarray(x, dtype=np.float32)
    seq = x[:, :288].reshape(-1,12,2,12).transpose(0,3,1,2)
    shoulder, elbow, wrist = seq[:,:,0:2], seq[:,:,2:4], seq[:,:,4:6]
    upper, lower = elbow-shoulder, wrist-elbow
    reach = wrist-shoulder
    norm = lambda v: np.linalg.norm(v, axis=-1)
    extension = (upper*lower).sum(-1)/np.maximum(norm(upper)*norm(lower),1e-5)
    velocity = np.diff(reach,axis=1)
    speed = norm(velocity)
    acceleration = np.diff(velocity,axis=1)
    parts = [x, reach, norm(reach), extension, np.diff(extension,axis=1),
             velocity, speed, norm(acceleration), speed.max(1), speed.mean(1)]
    return np.concatenate([a.reshape(len(x),-1) for a in parts],axis=1)
