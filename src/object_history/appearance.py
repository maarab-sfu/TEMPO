"""Appearance features for fixed-location presence checks and person comparison."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.object_history.geometry import expand_box

PATCH = 48


@dataclass
class Patch:
    gray: np.ndarray       # zero-mean, unit-norm intensity
    edges: np.ndarray      # zero-mean, unit-norm gradient magnitude
    hist: np.ndarray       # square-rooted, unit-norm HSV histogram


def _unit(values):
    values = values.astype(np.float32).ravel()
    values = values - values.mean()
    norm = float(np.linalg.norm(values))
    return values / norm if norm > 1e-6 else np.zeros_like(values)


def patch(image, box, pad=0.1):
    """Describe the image region inside ``box`` (in ``image`` pixels)."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in expand_box(box, pad, width, height))
    x2, y2 = max(x2, x1 + 2), max(y2, y1 + 2)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        crop = np.zeros((2, 2, 3), np.uint8)
    small = cv2.resize(crop, (PATCH, PATCH), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32), (3, 3), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 3, 3], [0, 180, 0, 256, 0, 256]).ravel()
    hist = np.sqrt(hist / max(hist.sum(), 1e-6))
    return Patch(_unit(gray), _unit(np.hypot(gx, gy)), hist / max(np.linalg.norm(hist), 1e-6))


def similarity(a, b):
    """Similarity in [-1, 1] that tolerates moderate lighting changes."""
    structure = 0.5 * float(a.gray @ b.gray) + 0.5 * float(a.edges @ b.edges)
    color = 2 * float(a.hist @ b.hist) - 1
    return 0.75 * structure + 0.25 * color


def best_similarity(candidate, templates):
    return max((similarity(candidate, template) for template in templates), default=-1.0)


# -- people ------------------------------------------------------------------------

def person_descriptor(image, box, mask=None):
    """Upper- and lower-body colour histograms of a person crop (image pixels)."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, max(x2, x1 + 2)), min(height, max(y2, y1 + 2))
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    if mask is not None:
        region = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)[y1:y2, x1:x2]
        if region.sum() < 0.15 * region.size:
            region = None
    else:
        region = None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    rows = crop.shape[0]
    parts = []
    # Skip the head and feet: they carry little clothing colour.
    for top, bottom in ((0.15, 0.55), (0.55, 0.95)):
        a, b = int(rows * top), max(int(rows * bottom), int(rows * top) + 1)
        part_mask = None if region is None else region[a:b]
        hist = cv2.calcHist([hsv[a:b]], [0, 1, 2], part_mask, [12, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
        hist = np.sqrt(hist / max(hist.sum(), 1e-6))
        parts.append(hist / max(np.linalg.norm(hist), 1e-6))
    return np.concatenate(parts) / np.sqrt(2)


def mean_descriptor(descriptors):
    descriptors = [d for d in descriptors if d is not None]
    if not descriptors:
        return None
    mean = np.mean(descriptors, axis=0)
    return mean / max(np.linalg.norm(mean), 1e-6)


def descriptor_similarity(a, b):
    if a is None or b is None:
        return None
    return float(a @ b)
