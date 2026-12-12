"""Video handling for DeepGuard 2.0.

legacy_frames(): the original rule, every 30th frame (frames 30, 60, ...).
adaptive_frames(): FPS-aware sampling, about `per_second` frames per second,
    at least `min_frames` frames, at most `max_frames`; works for videos
    shorter than 30 frames (the original divides by frame_count // 30 == 0
    there and crashes with ZeroDivisionError).

Both read with OpenCV and raise VideoError for unreadable files or videos
with no decodable frame.
"""
import cv2
import numpy as np


class VideoError(ValueError):
    pass


def _open(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        raise VideoError('The video could not be opened (corrupted file or unsupported format).')
    return cap


def legacy_frames(path):
    """Yield (frame_index, RGB frame) for every 30th frame, as the original app does."""
    cap = _open(path)
    n = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
            if n % 30 == 0:
                yield n, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def probe(path):
    cap = _open(path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()
    return {'fps': round(float(fps), 3), 'frame_count_reported': count}


def adaptive_frames(path, per_second=1.0, min_frames=3, max_frames=32):
    """Decode the whole video once and return [(frame_index, seconds, RGB frame)]."""
    info = probe(path)
    cap = _open(path)
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
            if len(frames) > 20000:          # about 11 minutes at 30 fps; keep memory bounded
                break
    finally:
        cap.release()
    if not frames:
        raise VideoError('The video contains no decodable frames.')
    fps = info['fps'] if info['fps'] > 0 else 30.0
    n = len(frames)
    want = int(round(n / fps * per_second))
    k = int(min(max(want, min_frames), max_frames, n))
    idx = np.unique(np.linspace(0, n - 1, k).round().astype(int))
    return [(int(i), round(i / fps, 3), cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB)) for i in idx]


def aggregate(frame_probs, threshold=0.5, window=3):
    """Mean probability, share of frames above threshold, and the most suspicious run of frames."""
    p = np.asarray(frame_probs, np.float64)
    if p.size == 0:
        raise VideoError('No frame could be analysed.')
    w = int(min(window, p.size))
    rolling = np.convolve(p, np.ones(w) / w, mode='valid')
    j = int(np.argmax(rolling))
    return {'mean_probability_fake': float(p.mean()),
            'frames_above_threshold': int((p > threshold).sum()),
            'frames_analysed': int(p.size),
            'std_between_frames': float(p.std()),
            'most_suspicious_window': {'start_frame_pos': j, 'end_frame_pos': j + w - 1,
                                       'mean_probability_fake': float(rolling[j])}}
