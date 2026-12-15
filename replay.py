"""Review near-side swings in a rear-court badminton video.

Install mediapipe, opencv-python and numpy. Supply a MediaPipe Pose Landmarker
.task model and an input video. Output is silent, with candidate times burned in.
"""
import argparse
import subprocess
from pathlib import Path

from collections import Counter
from events import detect, rally_events, consolidate
import csv
from predict import stroke_at, describe_hit, overhead_prediction
from shuttle import draw_trail, track, tracknet

import cv2
import mediapipe as mp
import numpy as np

BONES = [(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),
         (23,24),(23,25),(25,27),(24,26),(26,28)]


def find_candidates(poses, fps):
    """Find isolated peaks of wrist motion relative to the shoulders."""
    scores = np.zeros(len(poses))
    lag = max(1, round(fps * .10))
    for i in range(lag, len(poses)):
        a, b = poses[i-lag], poses[i]
        if a is None or b is None:
            continue
        torso = np.linalg.norm(b[11,:2] - b[23,:2])
        for wrist, shoulder in [(15,11),(16,12)]:
            if min(a[wrist,2], b[wrist,2]) < .5:
                continue
            delta = (b[wrist,:2]-b[shoulder,:2]) - (a[wrist,:2]-a[shoulder,:2])
            scores[i] = max(scores[i], np.linalg.norm(delta)/max(torso,10))
    if len(scores) < 3:
        return []
    smooth = np.convolve(scores, np.ones(3)/3, mode='same')
    peaks = []
    for i in np.argsort(-smooth):
        if smooth[i] < .40:
            break
        if all(abs(i-j) > .65*fps for j in peaks):
            peaks.append(int(i))
    return sorted(peaks)


def near_player(people, previous, height):
    """Prefer a large body low in the image and close to the last tracked hips."""
    best = None
    best_score = 0
    for person in people:
        hips = person[23:25, :2].mean(axis=0)
        shoulders = person[11:13, :2].mean(axis=0)
        torso = np.linalg.norm(hips - shoulders)
        if person[[11, 12, 23, 24], 2].mean() < .5 or hips[1] < .43 * height:
            continue
        score = hips[1] + 2 * torso
        if previous is not None:
            distance = np.linalg.norm(hips - previous[23:25, :2].mean(axis=0))
            score -= distance
        if score > best_score:
            best, best_score = person, score
    return best


def player_view(frame, window):
    """Use nearby frames to include the full swing and smooth the framing."""
    points = [p[p[:, 2] > .5, :2] for p in window if p is not None]
    if not points:
        return frame
    xy = np.vstack(points)
    center = (xy.min(axis=0) + xy.max(axis=0)) / 2
    radius = max(np.ptp(xy, axis=0).max() * .87, frame.shape[0] * .24)
    left, top = np.maximum(center - radius, 0).astype(int)
    right, bottom = np.ceil(center + radius).astype(int)
    crop = frame[top:bottom, left:right]
    return crop if crop.size else frame


def place(panel, image):
    height, width = image.shape[:2]
    scale = min(panel.shape[0] / height, panel.shape[1] / width)
    resized = cv2.resize(image, (round(width * scale), round(height * scale)))
    h, w = resized.shape[:2]
    x, y = (panel.shape[1] - w) // 2, (panel.shape[0] - h) // 2
    panel[y:y+h, x:x+w] = resized


def contact_candidates(poses, positions, fps):
    """Pair wrist peaks with a nearby sharp change in shuttle velocity."""
    span = max(2, round(.13 * fps))
    radius = round(.4 * fps)
    ranked = []
    for peak in find_candidates(poses, fps):
        for i in range(max(span, peak-radius), min(len(poses)-span, peak+radius+1)):
            if any(t not in positions for t in (i-span, i, i+span)):
                continue
            point = np.asarray(positions[i])
            path = [positions[t] for t in range(i-span, i+span+1) if t in positions]
            if len(path) < 2*span or np.linalg.norm(np.diff(path, axis=0), axis=1).max() > 3 * np.median(np.linalg.norm(np.diff(path, axis=0), axis=1)) + 5:
                continue
            incoming = point - positions[i-span]
            outgoing = positions[i+span] - point
            speeds = np.linalg.norm(incoming) * np.linalg.norm(outgoing)
            if speeds == 0 or incoming @ outgoing > .25 * speeds:
                continue
            reach = []
            for pose in poses[i-2:i+3]:
                if pose is None:
                    continue
                torso = np.linalg.norm(pose[11,:2] - pose[23,:2])
                if min(np.linalg.norm(incoming), np.linalg.norm(outgoing)) < .18 * torso:
                    continue
                for wrist in pose[15:17]:
                    if wrist[2] >= .4:
                        reach.append(np.linalg.norm(point-wrist[:2]) / max(10, torso))
            if reach and min(reach) <= 1.6:
                score = np.linalg.norm(outgoing-incoming) / (1 + abs(i-peak)/fps)
                ranked.append((score, i, peak))
    selected = []
    for _, i, peak in sorted(ranked, reverse=True):
        if all(abs(i-t) > .45*fps and peak != other for t, other in selected):
            selected.append((i, peak))
    return sorted(t for t, _ in selected)


def render_rally(cap, poses, positions, fps, args):
    contacts = contact_candidates(poses, positions, fps)
    offset = getattr(args, 'offset', 0)
    if getattr(args, 'baseline', False):
        candidates = events = detect(poses, positions, fps, contacts, stroke_at)
    else:
        candidates = rally_events(poses, positions, fps, contacts, stroke_at,
                                  find_candidates(poses, fps))
        events = consolidate(candidates, fps)
    estimates = {e.frame: describe_hit(poses,positions,e.frame,fps)
                 for e in events if e.kind == 'hit'}
    motion = {}
    for frame,(label,hand) in estimates.items():
        if label == 'Overhead':
            result, evidence = overhead_prediction(poses,positions,frame,fps)
            estimates[frame] = (result,hand)
            if evidence:
                center,height,accel,flight = evidence
                motion[frame] = (round(offset+center/fps,3),round(float(height),3),
                                 round(float(accel),1),flight)
    print('Stroke estimates:',Counter(stroke for stroke,hand in estimates.values()))
    with args.output.with_suffix('.events.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['match_seconds','clip_seconds','kind','evidence','decision','stroke_estimate','hand_estimate',
                         'raised_wrist_seconds','height_torsos','accel_torsos_s2','flight_image'])
        for e in candidates:
            decision = ('merged' if e not in events else
                        'review' if e.kind=='review' else 'counted')
            writer.writerow([round(offset+e.frame/fps,3),round(e.frame/fps,3),
                             e.kind,e.label,decision,
                             *estimates.get(e.frame,('','')), *motion.get(e.frame,('','','',''))])
    if getattr(args, 'review', None):
        from review import audit
        audit(args.review, args.output.with_suffix('.audit.csv'), events, fps, offset)
    counts = Counter()
    for event in events:
        print(f"{event.frame/fps:.2f}s: {event.label} ({event.kind})")
    print("Estimated events:", Counter(e.kind for e in events))
    cmd = [args.ffmpeg, '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
           '-s', '1280x800', '-r', str(fps / 2), '-i', '-', '-c:v', 'libx264',
           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(args.output)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for i, pose in enumerate(poses):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError('Incomplete replay')
            if pose is not None:
                for a, b in BONES:
                    if min(pose[[a, b], 2]) > .5:
                        cv2.line(frame, tuple(pose[a, :2].astype(int)),
                                 tuple(pose[b, :2].astype(int)), (80, 240, 150), 1, cv2.LINE_AA)
            draw_trail(frame, positions, i, fps)
            board = np.full((800, 1280, 3), 24, np.uint8)
            place(board[:720], frame)
            status = 'Shuttle estimate' if i in positions else 'Shuttle uncertain'
            for event in events:
                if i == event.frame:
                    counts[event.kind] += 1
                if event.frame <= i < event.frame + round(.85*fps):
                    status = {'Hit?':'Possible hit - swing','Flight turn?':'Possible hit - flight'}.get(
                        event.label,event.label)
                    if event.kind == 'hit':
                        stroke,hand = estimates[event.frame]
                        status = 'Hit - unclear' if stroke == 'Unknown' else stroke + '?'
                        if hand == 'Backhand':
                            status += ' / BH?' if len(status)>14 else ' / Backhand?'
            summary = (f"NEAR SIDE    Hits {counts['hit']}     Serves {counts['serve']}     "
                       f"Pickups {counts['pickup']}     Review {counts['review']}")
            cv2.rectangle(board, (0,0), (820,46), (24,24,24), -1)
            cv2.putText(board, summary, (18,31), cv2.FONT_HERSHEY_SIMPLEX,
                        .74, (225,245,240), 2, cv2.LINE_AA)
            minutes, seconds = divmod(int(offset+i/fps),60)
            for label, x, color in [('RALLY LENS', 28, (80, 240, 150)),
                                    (status, 390, (0, 220, 255)),
                                    (f'{minutes:02d}:{seconds:02d}    0.5x', 995, (240, 240, 240))]:
                cv2.putText(board, label, (x, 770), cv2.FONT_HERSHEY_SIMPLEX,
                            .85, color, 2, cv2.LINE_AA)
            enc.stdin.write(board.tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError('Replay encoding failed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('video','model','output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--ffmpeg', default='ffmpeg')
    parser.add_argument('--shuttle', action='store_true',
                        help='Render the entire rally with a white shuttle trail at half speed')
    parser.add_argument("--tracknet", type=Path, help="Use the 32-channel TrackNetV3 ONNX export (requires onnxruntime)")
    parser.add_argument('--save-tracks',type=Path,help='Write poses and shuttle positions to NPZ')
    parser.add_argument('--baseline', action='store_true', help='Use original strict contact rules')
    parser.add_argument('--review', type=Path, help='Export comparison CSV beside shuttle replay')
    parser.add_argument('--offset', type=float, default=0, help='Clip start in original match seconds')
    args = parser.parse_args()
    if (args.review or args.save_tracks or args.baseline) and not (args.shuttle or args.tracknet):
        parser.error('event options require --tracknet or --shuttle')
    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0:
        raise ValueError('Cannot decode video')
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)),
        num_poses=3, running_mode=mp.tasks.vision.RunningMode.IMAGE)
    poses = []
    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as model:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h,w = frame.shape[:2]
            previous = poses[-1] if poses else None
            left, top, right, bottom = 0, 0, w, h
            if previous is not None:
                center = previous[23:25, :2].mean(axis=0)
                torso = np.linalg.norm(center - previous[11:13, :2].mean(axis=0))
                radius = max(4 * torso, .32 * h)
                left, top = np.clip(center - radius, 0, [w-1, h-1]).astype(int)
                right, bottom = np.clip(center + radius, [left+1, top+1], [w, h]).astype(int)
            rgb = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            det = model.detect(image)
            people = [np.array([(left + p.x*(right-left), top + p.y*(bottom-top), p.visibility) for p in landmarks])
                      for landmarks in det.pose_landmarks]
            poses.append(near_player(people, previous, h))
    print("Tracked frames:", sum(p is not None for p in poses), "/", len(poses))
    peaks = find_candidates(poses,fps)
    print('Candidate times (s):', [round(i/fps,2) for i in peaks], flush=True)
    if args.shuttle or args.tracknet:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        positions = tracknet(cap, args.tracknet) if args.tracknet else track(cap, fps)
        print("Shuttle estimates:", len(positions), "/", len(poses))
        if args.save_tracks:
            from benchmark import save_tracks
            save_tracks(args.save_tracks,poses,positions,fps,args.offset)
        render_rally(cap, poses, positions, fps, args)
        cap.release()
        return
    if not peaks:
        raise ValueError('No swing candidates found')
    cmd = [args.ffmpeg,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24',
           '-s','800x600','-r','30','-i','-','-c:v','libx264','-pix_fmt','yuv420p',
           '-movflags','+faststart',str(args.output)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
        for n,peak in enumerate(peaks,1):
            start=max(0,peak-round(.45*fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES,start)
            for i in range(start,min(len(poses),peak+round(.65*fps)+1)):
                ok, frame=cap.read()
                if not ok:
                    break
                board=np.full((600,800,3),25,np.uint8)
                # Keep the raw view beside the overlay so small shuttle pixels stay visible.
                place(board[95:535,400:], frame)
                pose=poses[i]
                if pose is not None:
                    for a,b in BONES:
                        if min(pose[[a,b],2])>.5:
                            cv2.line(frame,tuple(pose[a,:2].astype(int)),
                                     tuple(pose[b,:2].astype(int)),(80,240,150),2,cv2.LINE_AA)
                margin = round(.2 * fps)
                window = poses[max(0, i-margin):i+margin+1]
                place(board[95:535,:400], player_view(frame, window))
                for label,point in [(f'Swing candidate {n} / {len(peaks)}',(16,34)),
                                    ('Near-side pose',(16,78)),('Original frames',(416,78)),
                                    (f'Video {i/fps:.2f}s   |   motion peak {peak/fps:.2f}s',(16,574))]:
                    cv2.putText(board,label,point,cv2.FONT_HERSHEY_SIMPLEX,.7,(245,245,245),1,cv2.LINE_AA)
                repeats=round((i-start+1)*90/fps)-round((i-start)*90/fps)
                enc.stdin.write(board.tobytes()*repeats)
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError('Replay encoding failed')
    cap.release()


if __name__ == '__main__':
    main()
