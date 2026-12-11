"""Video decoding helpers for long, mostly fixed-camera footage."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import queue
import threading

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    fps: float
    frame_count: int
    width: int
    height: int

    @property
    def duration(self):
        return self.frame_count / self.fps

    def time_of(self, frame_index):
        return frame_index / self.fps

    def frame_at(self, seconds):
        return min(self.frame_count - 1, max(0, round(seconds * self.fps)))


def probe(path):
    path = Path(path)
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not capture.isOpened() or not (math.isfinite(fps) and fps > 0) or not (
            math.isfinite(count) and count >= 1
        ) or min(width, height) < 1:
            raise ValueError(f"Could not read the frame rate, length and size of {path}")
        return VideoInfo(path.resolve(), float(fps), int(count), width, height)
    finally:
        capture.release()


def fingerprint(path, chunk=1 << 20):
    """Cheap content fingerprint: size plus hashes of the first and last megabyte."""
    path = Path(path)
    size = path.stat().st_size
    digest = hashlib.sha256(str(size).encode())
    with path.open("rb") as stream:
        digest.update(stream.read(chunk))
        if size > chunk:
            stream.seek(max(0, size - chunk))
            digest.update(stream.read(chunk))
    return digest.hexdigest()[:16]


def processing_size(info, max_side):
    scale = min(1.0, max_side / max(info.width, info.height))
    return max(2, round(info.width * scale / 2) * 2), max(2, round(info.height * scale / 2) * 2)


def resize(image, size):
    if image.shape[1] == size[0] and image.shape[0] == size[1]:
        return image
    interpolation = cv2.INTER_AREA if image.shape[1] > size[0] else cv2.INTER_LINEAR
    return cv2.resize(image, size, interpolation=interpolation)


def sample_indices(info, interval_seconds, start=0.0, stop=None):
    first = info.frame_at(start)
    last = info.frame_count if stop is None else min(info.frame_count, info.frame_at(stop) + 1)
    step = max(1.0, interval_seconds * info.fps)
    indices = []
    position = float(first)
    while round(position) < last:
        indices.append(int(round(position)))
        position += step
    return indices


def iter_frames(info, indices, size=None, prefetch=8):
    """Yield (index, image) for sorted indices, decoding in a background thread.

    Nearby frames are reached by grabbing (decode without conversion); distant
    frames are reached by seeking. Unreadable frames are skipped.
    """
    indices = sorted(set(int(i) for i in indices))
    buffer: queue.Queue = queue.Queue(maxsize=prefetch)
    stop_event = threading.Event()
    done = object()

    def produce():
        capture = cv2.VideoCapture(str(info.path))
        try:
            position = -1  # index of the next frame the decoder will return
            for index in indices:
                if stop_event.is_set():
                    break
                if position < 0 or index < position or index - position > max(90, 4 * info.fps):
                    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                    position = index
                while position < index:
                    if not capture.grab():
                        break
                    position += 1
                ok, image = capture.read()
                position += 1 if ok else 0
                if not ok:
                    position = -1
                    continue
                if size is not None:
                    image = resize(image, size)
                while not stop_event.is_set():
                    try:
                        buffer.put((index, image), timeout=0.5)
                        break
                    except queue.Full:
                        continue
        except Exception as exc:  # surfaced in the consumer
            buffer.put(exc)
        finally:
            capture.release()
            buffer.put(done)

    thread = threading.Thread(target=produce, daemon=True)
    thread.start()
    try:
        while True:
            item = buffer.get()
            if item is done:
                break
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        stop_event.set()
        # Drain so the producer can exit if it is blocked on a full queue.
        while thread.is_alive():
            try:
                buffer.get(timeout=0.1)
            except queue.Empty:
                pass
        thread.join(timeout=1)


def read_frames(info, indices, size=None):
    return dict(iter_frames(info, indices, size))


def write_jpeg(path, image, quality=85):
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise OSError(f"Could not encode {path}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    data.tofile(str(path))


def read_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Could not read {path}")
    return image
