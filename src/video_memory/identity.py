"""Decide which tracks are the same person.

Three kinds of evidence, as a person would use them:
    * the overall look       re-identification fingerprints (``reid``)
    * telling details        sleeves, headgear, hair, man or woman (``looks``), in doubtful cases: the
                             answers about one person also vary, so small differences only count when
                             somebody else looks just as similar, and none do when the look is certain
    * time and place         nobody is in two places at once; somebody who vanishes from a seat
                             and is seen on it a moment later is probably the same person
When in doubt two pieces stay apart: a person in two parts is easier to live with than two people
in one.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.object_history.geometry import box_iou


@dataclass
class IdentityConfig:
    join_similarity: float = 0.68  # join people who look at least this alike, after ...
    look_weight: float = 0.3       # ... subtracting this much of the difference in details ...
    unknown_look: float = 0.08     # ... or this, when the details could not be seen ...
    sure_similarity: float = 0.80  # ... unless they look at least this alike anyway (2: never sure enough) ...
    clear_look: float = 0.2        # ... and this much difference is noise in the answers and costs nothing ...
    rival: float = 0.06            # ... except when somebody else looks as alike, give or take this much ...
    same_place: float = 0.08       # ... and adding this if one carries on where the other stopped:
    same_place_gap: float = 10.0   # within this many seconds ...
    same_place_iou: float = 0.3    # ... and with this much overlap
    chunk: int = 10                # observations averaged into one view of a piece
    max_views: int = 12            # views kept per piece
    same_box: float = 0.8          # a box this much inside a simultaneous one is the same person detected twice
    max_conflicts: int = 1         # simultaneous sightings tolerated (detector noise)
    glimpse_similarity: float = 0.7  # a glimpse belongs to a known person it looks this much like ...
    glimpse_margin: float = 0.05     # ... and this much more than anybody else who was not elsewhere


def unit(vector):
    return vector / max(float(np.linalg.norm(vector)), 1e-6)


def views_of(vectors, quality, config):
    """A piece as a few mean views, so that sitting, standing and turning away all stay represented."""
    size = max(config.chunk, int(np.ceil(len(vectors) / config.max_views)))
    return np.stack([unit((vectors[s:s + size] * quality[s:s + size, None]).sum(axis=0))
                     for s in range(0, len(vectors), size)])


def view_quality(boxes, size, tall=0.25):
    """Large, whole people make reliable fingerprints; tiny or cut-off ones do not."""
    width, height = size
    margin = 0.01 * max(width, height)
    boxes = np.asarray(boxes, dtype=float)
    cut = ((boxes[:, 0] <= margin) | (boxes[:, 1] <= margin) | (boxes[:, 2] >= width - margin)
           | (boxes[:, 3] >= height - margin))
    return np.clip((boxes[:, 3] - boxes[:, 1]) / (tall * height), 0.2, 1.0) * np.where(cut, 0.4, 1.0)


def _contained(a, b):
    """Share of the smaller box that lies inside the other."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return max(0.0, width) * max(0.0, height) / max(smaller, 1e-6)


def _conflicts(a, b, same_box):
    """How often two pieces are seen at the same moment in different places."""
    return sum(_contained(a[k], b[k]) < same_box for k in a.keys() & b.keys())


def _carries_on(a, b, config):
    """Does one piece start where and when the other stopped?"""
    for before, after in ((a, b), (b, a)):
        (_, end, box), (start, _, _) = before["span"], after["span"]
        if 0 < start - end <= config.same_place_gap:
            return box_iou(box, after["first_box"]) >= config.same_place_iou
    return False


def difference(looks, other, strongest=3):
    """How differently two people answer, over the few questions where they differ most (0..1)."""
    gaps = np.abs(np.asarray(looks) - np.asarray(other))
    return np.sort(gaps, axis=-1)[..., -strongest:].mean(axis=-1)


def join(pieces, config):
    """Group pieces into people. Returns one group number per piece.

    A piece is {"views": fingerprints, "boxes": {sample: box}, "span": (start, end, last box),
    "first_box": box, "looks": answers or None}. Average-linkage clustering, best pair first;
    two pieces seen in different places at once are never joined, not even through a third one.
    """
    count = len(pieces)
    if count == 0:
        return []
    blocked, similar = np.zeros((count, count), dtype=int), np.full((count, count), -1.0)
    place = np.zeros((count, count), dtype=bool)
    for i in range(count):
        for j in range(i + 1, count):
            a, b = pieces[i], pieces[j]
            blocked[i, j] = blocked[j, i] = _conflicts(a["boxes"], b["boxes"], config.same_box)
            place[i, j] = place[j, i] = _carries_on(a, b, config)
            table = a["views"] @ b["views"].T
            # Every view of the shorter piece should have a counterpart in the other one.
            similar[i, j] = similar[j, i] = table.max(axis=1 if table.shape[0] <= table.shape[1] else 0).mean()
    weight = np.array([np.sqrt(len(p["boxes"])) for p in pieces])
    known = np.array([p.get("looks") is not None for p in pieces])
    width = max((len(p["looks"]) for p in pieces if p.get("looks") is not None), default=1)
    looks = np.stack([np.asarray(p["looks"], dtype=float) if k else np.zeros(width) for p, k in zip(pieces, known)])
    look_weight = weight * known
    alive = np.ones(count, dtype=bool)
    members = {i: [i] for i in range(count)}
    unknown = config.unknown_look if known.any() else 0.0

    def rivals(i):
        """For each j: does somebody who is certainly not j look as much like i, or the other way round?"""
        other = (blocked > config.max_conflicts) & alive
        mine = np.where(other, similar[i], -1.0).max(axis=1)
        theirs = np.where(other[i], similar, -1.0).max(axis=1)
        return np.maximum(mine, theirs) >= similar[i] - config.rival

    def row(i):
        noise = np.where(rivals(i), 0.0, config.clear_look)
        differ = np.clip(difference(looks, looks[i]) - noise, 0.0, None)
        penalty = np.where(known & known[i], config.look_weight * differ, unknown)
        values = similar[i] + config.same_place * place[i]
        values = np.where(values >= config.sure_similarity, values, values - penalty)
        values = np.where((blocked[i] > config.max_conflicts) | ~alive, -1.0, values)
        values[i] = -1.0
        return values

    score = np.stack([row(i) for i in range(count)])
    while True:
        i, j = np.unravel_index(int(np.argmax(score)), score.shape)
        if score[i, j] < config.join_similarity:
            break
        similar[i] = (weight[i] * similar[i] + weight[j] * similar[j]) / (weight[i] + weight[j])
        similar[:, i] = similar[i]
        blocked[i] += blocked[j]
        blocked[:, i] = blocked[i]
        place[i] |= place[j]
        place[:, i] = place[i]
        if look_weight[i] + look_weight[j] > 0:
            looks[i] = (look_weight[i] * looks[i] + look_weight[j] * looks[j]) / (look_weight[i] + look_weight[j])
        weight[i] += weight[j]
        look_weight[i] += look_weight[j]
        known[i] |= known[j]
        members[i] += members.pop(j)
        alive[j] = False
        score[j] = score[:, j] = -1.0
        score[i] = row(i)
        score[:, i] = score[i]
    groups = [0] * count
    for number, rows in enumerate(members.values()):
        for index in rows:
            groups[index] = number
    return groups


def recognise(pieces, groups, glimpses, config):
    """Whom each glimpse (a piece too short to stand alone) shows: a group number, or None in doubt."""
    views, boxes = {}, {}
    for piece, group in zip(pieces, groups):
        views.setdefault(group, []).append(piece["views"])
        boxes.setdefault(group, {}).update(piece["boxes"])
    views = {group: np.concatenate(rows) for group, rows in views.items()}
    sure = []
    for index, glimpse in enumerate(glimpses):
        scores = {group: float((glimpse["views"] @ known.T).max()) for group, known in views.items()
                  if not _conflicts(glimpse["boxes"], boxes[group], config.same_box)}
        ranked = sorted(scores, key=scores.get, reverse=True)
        if not ranked or scores[ranked[0]] < config.glimpse_similarity:
            continue
        if len(ranked) > 1 and scores[ranked[0]] - scores[ranked[1]] < config.glimpse_margin:
            continue
        sure.append((scores[ranked[0]], index, ranked[0]))
    out = [None] * len(glimpses)
    for _, index, group in sorted(sure, reverse=True):  # the clearest first: two glimpses may want one moment
        if not _conflicts(glimpses[index]["boxes"], boxes[group], config.same_box):
            boxes[group].update(glimpses[index]["boxes"])
            out[index] = group
    return out
