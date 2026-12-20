"""Stream a local recording from FFmpeg and retain original video timestamps."""
import argparse
from fractions import Fraction
from pathlib import Path
import subprocess

import cv2
import numpy as np

from research.flight import identity, spots


def check_frame_count(video, decoded, reported, ffmpeg):
    if decoded <= 0:
        raise ValueError('No video frames decoded')
    if decoded == reported:
        return
    # A trimmed MP4 can still count packets outside its presentation edit list.
    probe = Path(ffmpeg).with_name('ffprobe')
    count = subprocess.check_output([
        str(probe), '-v', 'error', '-select_streams', 'v:0', '-count_frames',
        '-show_entries', 'stream=nb_read_frames', '-of', 'csv=p=0', str(video)
    ], text=True).strip()
    if count != str(decoded):
        raise ValueError(f'Decoded {decoded} frames, FFprobe counted {count}')


def scan(video, dest, ffmpeg='ffmpeg'):
    video = video.resolve(strict=True)
    key = identity(video)
    cap = cv2.VideoCapture(str(video))
    fps, count = cap.get(5), round(cap.get(7))
    width = 2 * round(cap.get(3)*180/max(1,cap.get(4)))
    cap.release()
    if width < 2 or not 15 <= fps <= 120:
        raise ValueError('Use a readable, local 15 to 120 fps recording')
    chunks = dest.parent / (dest.stem + '.parts')
    chunks.mkdir(exist_ok=True, parents=True)
    stamps = chunks/'timestamps.txt'
    args = [ffmpeg, '-nostdin', '-loglevel', 'error', '-xerror', '-i', str(video), '-map', '0:v:0',
            '-vf', f'scale={width}:360:flags=area', '-pix_fmt', 'bgr24',
            '-fps_mode', 'passthrough', '-enc_time_base:v', 'demux',
            '-stats_mux_pre', str(stamps), '-stats_mux_pre_fmt', '{n} {ptsi} {tbi}',
            '-f', 'rawvideo', '-y', '-']
    size = width*360*3
    rows, files, i = [], [], 0
    with subprocess.Popen(args, stdout=subprocess.PIPE, bufsize=2**20) as proc:
        while True:
            raw = proc.stdout.read(size)
            if raw:
                image = np.frombuffer(raw, np.uint8).reshape(360,width,3)
                rows.extend((i,*s) for s in spots(image))
                i += 1
            if i % 5000 == 0 or not raw:
                if rows:
                    part = chunks/f'{i}.npy'
                    np.save(part, np.asarray(rows, dtype='f'))
                    files.append(part)
                    rows.clear()
                print(i, 'frames decoded', flush=True)
            if not raw:
                break
        if proc.wait() != 0:
            raise RuntimeError('FFmpeg did not finish decoding')
    check_frame_count(video, i, count, ffmpeg)
    if key != identity(video):
        raise ValueError('Source changed while scanning')
    times = np.array([int(t)*float(Fraction(tb)) for _,t,tb in map(str.split,stamps.read_text().splitlines())])
    if len(times)!=i or np.any(np.diff(times)<0):
        raise ValueError('Missing or unordered presentation timestamps')
    points = np.concatenate([np.load(p) for p in files]) if files else np.empty((0,6),'f')
    tmp = dest.with_suffix('.writing.npz')
    np.savez_compressed(tmp, source=key, times=times, fps=fps, points=points, decoded_frames=i)
    tmp.replace(dest)
    for part in [*files,stamps]:
        part.unlink()
    if not any(chunks.iterdir()):
        chunks.rmdir()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--ffmpeg', default='ffmpeg')
    scan(**vars(parser.parse_args()))
