"""Decide which tracks are the same person, from person re-identification vectors.

The frame-to-frame linker goes wrong in two ways: it jumps to somebody else when people cross,
and it starts a new track after every occlusion. So first cut a track where the person in it
changes, then join pieces that look like the same person, however far apart in time. Two
pieces seen at the same moment in different places are never the same person.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np



@dataclass
class IdentityConfig:
    window: int = 8                # observations compared before and after a possible cut
    min_side: int = 3              # fewest observations on either side of a cut
    split_similarity: float = 0.72 # cut where the two sides look less alike than this
    join_similarity: float = 0.74  # join people who look at least this alike
    chunk: int = 10                # observations averaged into one view of a piece
    max_views: int = 12            # views kept per piece
    same_box: float = 0.8          # a box this much inside a simultaneous one is the same person detected twice
    max_conflicts: int = 1         # simultaneous sightings tolerated (detector noise)
    fill_samples: int = 15         # a piece this short may fill a gap in somebody's track ...
    fill_gap: int = 5              # ... if it starts and ends within this many samples of them ...
    fill_distance: float = 0.5     # ... within this many heights of where they were, plus ...
    fill_speed: float = 0.2        # ... this much per sample in between ...
    fill_similarity: float = 0.68  # ... and looks at least roughly like them


def unit(vector):
    return vector / max(float(np.linalg.norm(vector)), 1e-6)


def cut_points(vectors, config):
    """Positions where the person in a track changes: local minima of before/after similarity."""
    count = len(vectors)
    if count < 2 * config.min_side:
        return []
    similar = np.ones(count)
    for k in range(config.min_side, count - config.min_side + 1):
        before = unit(vectors[max(0, k - config.window):k].mean(axis=0))
        after = unit(vectors[k:k + config.window].mean(axis=0))
        similar[k] = float(before @ after)
    cuts = []
    for k in np.argsort(similar):
        if similar[k] >= config.split_similarity:
            break
        if all(abs(k - c) >= config.window for c in cuts):
            cuts.append(int(k))
    return sorted(cuts)


def views_of(vectors, quality, config):
    """A piece as a few mean views, so that sitting, standing and turning away all stay represented."""
    size = max(config.chunk, int(np.ceil(len(vectors) / config.max_views)))
    return np.stack([unit((vectors[s:s + size] * quality[s:s + size, None]).sum(axis=0))
                     for s in range(0, len(vectors), size)])


def view_quality(boxes, size):
    """Large, whole people make reliable fingerprints; tiny or cut-off ones do not."""
    width, height = size
    margin = 0.01 * max(width, height)
    boxes = np.asarray(boxes, dtype=float)
    cut = ((boxes[:, 0] <= margin) | (boxes[:, 1] <= margin) | (boxes[:, 2] >= width - margin)
           | (boxes[:, 3] >= height - margin))
    tall = np.clip((boxes[:, 3] - boxes[:, 1]) / (0.25 * height), 0.2, 1.0)
    return tall * np.where(cut, 0.4, 1.0)


def _contained(a, b):
    """Share of the smaller box that lies inside the other."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return max(0.0, width) * max(0.0, height) / max(smaller, 1e-6)


def _distance(a, b):
    """Between box centres, in heights of the taller box."""
    height = max(a[3] - a[1], b[3] - b[1], 1e-6)
    return float(np.hypot(a[0] + a[2] - b[0] - b[2], a[1] + a[3] - b[1] - b[3])) / 2 / height


def _conflicts(a, b, same_box):
    """How often two pieces are seen at the same moment in different places."""
    return sum(_contained(a[k], b[k]) < same_box for k in a.keys() & b.keys())


def join(pieces, config):
    """Group pieces into people. Each piece is {"views": array, "boxes": {sample: box}}.

    Average-linkage clustering, best pair first, with "cannot be one person" constraints.
    Returns one group number per piece.
    """
    count = len(pieces)
    if count == 0:
        return []
    blocked = np.zeros((count, count), dtype=int)
    for i in range(count):
        for j in range(i + 1, count):
            blocked[i, j] = blocked[j, i] = _conflicts(pieces[i]["boxes"], pieces[j]["boxes"], config.same_box)
    similar = np.full((count, count), -1.0)
    for i in range(count):
        for j in range(i + 1, count):
            table = pieces[i]["views"] @ pieces[j]["views"].T
            # Every view of the shorter piece should have a counterpart in the other one.
            similar[i, j] = similar[j, i] = table.max(axis=1 if table.shape[0] <= table.shape[1] else 0).mean()
    weight = np.array([np.sqrt(len(p["boxes"])) for p in pieces])
    members = {i: [i] for i in range(count)}
    score = np.where(blocked > config.max_conflicts, -1.0, similar)
    np.fill_diagonal(score, -1.0)
    while len(members) > 1:
        i, j = np.unravel_index(int(np.argmax(score)), score.shape)
        if score[i, j] < config.join_similarity:
            break
        wi, wj = weight[i], weight[j]
        similar[i] = (wi * similar[i] + wj * similar[j]) / (wi + wj)
        similar[:, i] = similar[i]
        blocked[i] += blocked[j]
        blocked[:, i] = blocked[i]
        weight[i] = wi + wj
        members[i] += members.pop(j)
        similar[j], similar[:, j], score[j], score[:, j] = -1.0, -1.0, -1.0, -1.0
        score[i] = np.where(blocked[i] > config.max_conflicts, -1.0, similar[i])
        score[i, i] = -1.0
        for k in range(count):
            if k not in members:
                score[i, k] = -1.0
        score[:, i] = score[i]
    groups = [0] * count
    for number, rows in enumerate(members.values()):
        for row in rows:
            groups[row] = number
    return fill_gaps(pieces, groups, config)


def fill_gaps(pieces, groups, config):
    """Give short pieces (a close-up, a half-hidden person) to whoever is missing at that moment and place."""
    groups = list(groups)
    for i in sorted(range(len(pieces)), key=lambda i: len(pieces[i]["boxes"])):
        piece = pieces[i]["boxes"]
        if len(piece) > config.fill_samples:
            break
        start, end = min(piece), max(piece)
        best = None
        for group in set(groups) - {groups[i]}:
            members = [p for p, g in zip(pieces, groups) if g == group]
            boxes = {k: b for p in members for k, b in p["boxes"].items()}
            before = next((k for k in range(start - 1, start - 1 - config.fill_gap, -1) if k in boxes), None)
            after = next((k for k in range(end + 1, end + 1 + config.fill_gap) if k in boxes), None)
            if before is None or after is None or piece.keys() & boxes.keys():
                continue
            if any(_distance(boxes[k], piece[seam]) > config.fill_distance + config.fill_speed * abs(k - seam)
                   for k, seam in ((before, start), (after, end))):
                continue
            similar = float((pieces[i]["views"] @ np.concatenate([p["views"] for p in members]).T).max(axis=1).mean())
            if similar >= config.fill_similarity and (best is None or similar > best[0]):
                best = (similar, group)
        if best:
            groups[i] = best[1]
    return groups
