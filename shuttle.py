"""Conservative white shuttle tracking for fixed-camera singles rallies."""
from collections import deque

import cv2
import numpy as np


def candidates(before, frame, after):
    # A white shuttle brightens all channels against both adjacent frames.
    motion = cv2.subtract(frame, np.maximum(before, after))
    detail = cv2.morphologyEx(frame, cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8))
    score = np.minimum(motion, detail)
    mask = ((score > 35) & (frame > 120)).astype(np.uint8)
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    points = []
    change = cv2.absdiff(before, after)
    for (x, y, w, h, area), center in zip(stats[1:], centers[1:]):
        if not 2 <= area <= 45 or max(w, h) > 11:
            continue
        strength = score[y:y+h, x:x+w].max()
        patch = change[max(0, y-10):y+11, max(0, x-10):x+11]
        if strength >= 85 and np.count_nonzero(patch > 25) < 70:
            points.append(center)
    return points


def track(cap, fps):
    """Link compact moving spots only when several frames agree on motion."""
    def read_frames():
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield frame
    try:
        return track_frames(read_frames(), fps)
    finally:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)


def track_frames(images, fps):
    """Link white shuttle candidates in a stream or an in-memory window."""
    lag = max(1, round(.1 * fps))
    frames = deque(maxlen=2 * lag + 1)
    tracks = []
    result = {}
    index = 0
    for frame in images:
        scale = 360 / frame.shape[0]
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        frames.append(small.min(axis=2))
        index += 1
        if len(frames) < frames.maxlen:
            continue
        t = index - lag - 1
        points = candidates(frames[0], frames[lag], frames[-1])
        tracks = [line for line in tracks if t - line[-1][0] <= 3]
        for line in sorted(tracks, key=len, reverse=True):
            if not points:
                break
            last, pos = line[-1]
            gap = t - last
            prediction = pos
            limit = 13 * gap
            if len(line) > 1:
                earlier, start = line[max(0, len(line)-4)]
                prediction = pos + (pos-start) * gap / (last-earlier)
                limit = 2.8 + gap
            distances = np.linalg.norm(np.asarray(points)-prediction, axis=1)
            best = distances.argmin()
            if distances[best] > limit:
                continue
            line.append((t, points.pop(best)))
            if len(line) >= 6 and np.linalg.norm(line[-1][1]-line[-6][1]) >= 5:
                for stamp, point in line[-6:]:
                    result.setdefault(stamp, tuple(np.rint(point / scale).astype(int)))
        tracks.extend([[(t, point)] for point in points])
    return result


def draw_trail(frame, positions, index, fps):
    previous = None
    for stamp in range(index-round(.35*fps), index+1):
        if stamp not in positions:
            continue
        point = positions[stamp]
        if previous is not None:
            time, start = previous
            gap = stamp-time
            if gap <= 3 and np.linalg.norm(np.subtract(point, start)) < gap*frame.shape[0]*.05:
                cv2.line(frame, start, point, (0, 185, 255), 2, cv2.LINE_AA)
        previous = stamp, point
    if index in positions:
        cv2.circle(frame, positions[index], 8, (0, 240, 255), 2, cv2.LINE_AA)


def tracknet(cap, model_path):
    """Run the 32-channel tracknet3_fp32.onnx export on a fixed-camera clip."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'])
    name = session.get_inputs()[0].name
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def read_rgb():
        ok, frame = cap.read()
        if ok:
            return cv2.resize(frame, (640, 360))[:, :, ::-1].transpose(2, 0, 1)

    samples = []
    for index in np.linspace(0, max(0, count-1), min(count, 31), dtype=int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        sample = read_rgb()
        if sample is not None:
            samples.append(sample)
    if not samples:
        raise ValueError("No frames available for background estimation")
    batch = np.zeros((1, 32, 360, 640), dtype=np.float32)
    batch[0, :3] = np.median(samples, axis=0) / 255
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    positions = {}
    offset = 0
    while True:
        frames = []
        for _ in range(8):
            frame = read_rgb()
            if frame is None:
                break
            frames.append(frame)
        if not frames:
            break
        for j in range(8):
            batch[0, 3+j*3:6+j*3] = frames[min(j, len(frames)-1)] / 255
        maps = session.run(None, {name: batch})[0][0]
        for j, heat in enumerate(maps[:len(frames)]):
            _, peak, _, (x, y) = cv2.minMaxLoc(heat)
            if peak >= .5:
                positions[offset+j] = (round(x*width/640), round(y*height/360))
        offset += len(frames)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    return positions
