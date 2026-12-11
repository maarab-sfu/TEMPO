"""Small numeric helpers for boxes and low-resolution masks."""
from __future__ import annotations

import math

import numpy as np


def box_area(box):
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def box_center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def box_diagonal(box):
    return math.hypot(box[2] - box[0], box[3] - box[1])


def center_distance(a, b):
    (ax, ay), (bx, by) = box_center(a), box_center(b)
    return math.hypot(ax - bx, ay - by)


def expand_box(box, ratio, width, height):
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * ratio, (y2 - y1) * ratio
    return (max(0.0, x1 - dx), max(0.0, y1 - dy), min(float(width), x2 + dx), min(float(height), y2 + dy))


def scale_box(box, factor):
    return tuple(value * factor for value in box)


def median_box(boxes):
    return tuple(float(v) for v in np.median(np.asarray(boxes, dtype=float), axis=0))


def mask_box(mask):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))


def rle_encode(mask):
    """Run lengths of a boolean mask in row-major order, starting with a zero run."""
    flat = np.asarray(mask, dtype=bool).ravel()
    if not flat.size:
        return []
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    bounds = np.concatenate(([0], changes, [flat.size]))
    runs = np.diff(bounds).tolist()
    return runs if not flat[0] else [0, *runs]


def rle_decode(runs, shape):
    flat = np.zeros(shape[0] * shape[1], dtype=bool)
    position, value = 0, False
    for run in runs:
        if value:
            flat[position:position + run] = True
        position += run
        value = not value
    if position != flat.size:
        raise ValueError(f"Mask runs cover {position} pixels, expected {flat.size}")
    return flat.reshape(shape)


def box_coverage(box, mask, scale):
    """Fraction of ``box`` (image pixels) covered by ``mask`` stored at ``scale`` of the image."""
    height, width = mask.shape
    x1 = int(max(0, math.floor(box[0] * scale)))
    y1 = int(max(0, math.floor(box[1] * scale)))
    x2 = int(min(width, math.ceil(box[2] * scale)))
    y2 = int(min(height, math.ceil(box[3] * scale)))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return float(mask[y1:y2, x1:x2].mean())


def dilate(mask, pixels):
    import cv2

    if pixels <= 0:
        return mask
    kernel = np.ones((2 * pixels + 1, 2 * pixels + 1), np.uint8)
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def border_side(box, width, height, margin):
    """Name the image border a box touches, preferring the closest one."""
    gaps = {"left": box[0], "top": box[1], "right": width - box[2], "bottom": height - box[3]}
    side, gap = min(gaps.items(), key=lambda item: item[1])
    return side if gap <= margin else None


def format_time(seconds):
    seconds = max(0.0, float(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours >= 1:
        return f"{int(hours)}:{int(minutes):02d}:{secs:04.1f}"
    return f"{int(minutes)}:{secs:04.1f}"
