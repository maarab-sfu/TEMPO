"""Link per-second person detections into tracks, decide which tracks are one person, and summarise them."""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.object_history.geometry import border_side, box_center, box_iou
from src.video_memory.identity import IdentityConfig, join, recognise, unit, view_quality, views_of


@dataclass
class LinkConfig:
    min_score: float = 0.4
    max_gap: float = 2.1            # seconds a track survives without a detection
    duplicate_iou: float = 0.7      # two boxes overlapping this much are one person detected twice
    min_iou: float = 0.35           # somebody who stays put overlaps their last box this much ...
    min_similarity: float = 0.72    # ... and looks like the last few sightings
    crowded_iou: float = 0.2        # if somebody else overlaps this much, be strict about the look:
    crowded_similarity: float = 0.82
    step: float = 0.8               # somebody who walks moves at most this many heights per second,
    size_ratio: float = 1.43        # ... keeps about the same size,
    walk_similarity: float = 0.76   # ... looks like before,
    walk_margin: float = 0.12       # ... and clearly more so than anybody else nearby
    min_sightings: int = 3          # shorter tracks are glimpses, kept only if they clearly show a known person
    stop_seconds: float = 5.0       # standing still this long counts as a stop
    stop_motion: float = 0.35       # "still" = feet move less than this many heights


@dataclass
class Observation:
    position: int          # sample position in the scan
    t: float
    box: tuple             # processing-image pixels
    score: float
    detection: int         # index into the sample's people list
    vector: np.ndarray | None = None  # re-identification fingerprint


@dataclass
class PersonTrack:
    id: int
    observations: list = field(default_factory=list)
    identity: int = 0      # tracks of the same person share this number

    @property
    def first(self):
        return self.observations[0]

    @property
    def last(self):
        return self.observations[-1]

    @property
    def duration(self):
        return self.last.t - self.first.t


def _height(box):
    return max(1.0, box[3] - box[1])


def _feet(box):
    return ((box[0] + box[2]) / 2, box[3])


def _sightings(sample, vectors, config):
    """Confident detections of one moment, each person once (the larger, surer box wins)."""
    def size(index):
        person = sample.people[index]
        return person.score * math.sqrt(max(0.0, (person.box[2] - person.box[0]) * (person.box[3] - person.box[1])))

    kept = []
    for index in sorted((i for i, p in enumerate(sample.people) if p.score >= config.min_score), key=size, reverse=True):
        if all(box_iou(sample.people[index].box, sample.people[k].box) < config.duplicate_iou for k in kept):
            kept.append(index)
    return [Observation(sample.index, sample.t, tuple(sample.people[i].box), sample.people[i].score, i,
                        vectors[(sample.index, i)]) for i in kept]


def _rival(table, r, c):
    """The best competing value in the same row or column."""
    return max(np.delete(table[r], c).max(initial=0.0), np.delete(table[:, c], r).max(initial=0.0))


def _continue(active, found, config):
    """Pairs (track, sighting) that are certainly the same person one moment later."""
    if not active or not found:
        return []
    overlap = np.array([[box_iou(track.last.box, o.box) for o in found] for track in active])
    recent = np.stack([unit(np.mean([o.vector for o in track.observations[-5:]], axis=0)) for track in active])
    similar = recent @ np.stack([o.vector for o in found]).T
    pairs = []
    for r, c in zip(*linear_sum_assignment(-overlap)):
        if overlap[r, c] < config.min_iou:
            continue
        crowded = _rival(overlap, r, c) >= config.crowded_iou
        if similar[r, c] >= (config.crowded_similarity if crowded else config.min_similarity):
            pairs.append((r, c))
    # One sample a second: somebody walking may not overlap their last box at all.
    near = np.zeros_like(similar)
    for r, track in enumerate(active):
        for c, sighting in enumerate(found):
            before, after = track.last.box, sighting.box
            jump = math.dist(box_center(before), box_center(after)) / max(_height(before), _height(after))
            ratio = _height(after) / _height(before)
            if (jump <= config.step * (sighting.t - track.last.t) + 0.1
                    and 1 / config.size_ratio < ratio < config.size_ratio):
                near[r, c] = similar[r, c]
    rows, columns = {r for r, _ in pairs}, {c for _, c in pairs}
    for r, c in sorted(zip(*np.nonzero(near >= config.walk_similarity)), key=lambda rc: -near[rc]):
        if r in rows or c in columns or _rival(near, r, c) > near[r, c] - config.walk_margin:
            continue
        pairs.append((r, c))
        rows.add(r)
        columns.add(c)
    return pairs


def link_people(scan, vectors, config=None, progress=None):
    """The tracks of ``link_pieces`` without the glimpses."""
    return link_pieces(scan, vectors, config, progress)[0]


def link_pieces(scan, vectors, config=None, progress=None):
    """Follow each person from sample to sample, and stop at every doubt. Returns (tracks, glimpses).

    ``vectors`` maps (sample index, detection index) to a re-identification fingerprint. People who
    cross, hide or turn away end a track; ``assign_identities`` puts the pieces back together.
    """
    config = config or LinkConfig()
    tracks, active = [], []
    for number, sample in enumerate(scan.samples):
        found = _sightings(sample, vectors, config)
        active = [track for track in active if sample.t - track.last.t <= config.max_gap]
        matched = set()
        for r, c in _continue(active, found, config):
            active[r].observations.append(found[c])
            matched.add(c)
        fresh = [PersonTrack(0, [o]) for c, o in enumerate(found) if c not in matched]
        tracks += fresh
        active += fresh
        if progress and number % 50 == 0:
            progress("people", 0.4, f"Linking people: {sample.t:.0f}s")
    tracks.sort(key=lambda t: t.first.t)
    glimpses = [t for t in tracks if len(t.observations) < config.min_sightings]
    tracks = [t for t in tracks if len(t.observations) >= config.min_sightings]
    for number, track in enumerate(tracks + glimpses, start=1):
        track.id = track.identity = number
    return tracks, glimpses


def _piece(track, size, config, looks=None):
    """A track as ``identity.join`` wants it."""
    rows = track.observations
    quality = view_quality([o.box for o in rows], size) * np.array([o.score for o in rows])
    return {"views": views_of(np.stack([o.vector for o in rows]), quality, config),
            "boxes": {o.position: o.box for o in rows},
            "span": (track.first.t, track.last.t, track.last.box), "first_box": track.first.box, "looks": looks}


def assign_identities(tracks, size, config=None, looks=None):
    """Give all tracks of one person the same number, counted in order of first appearance.

    ``looks`` maps a track id to its answers to ``looks.QUESTIONS``.
    """
    config = config or IdentityConfig()
    pieces = [_piece(track, size, config, (looks or {}).get(track.id)) for track in tracks]
    numbers = {}
    for track, group in zip(tracks, join(pieces, config)):  # tracks are sorted by first appearance
        track.identity = numbers.setdefault(group, len(numbers) + 1)


def recognise_glimpses(tracks, glimpses, size, config=None):
    """The glimpses that clearly show somebody in ``tracks``, with that person's identity."""
    config = config or IdentityConfig()
    if not tracks or not glimpses:
        return []
    found = recognise([_piece(t, size, config) for t in tracks], [t.identity for t in tracks],
                      [_piece(g, size, config) for g in glimpses], config)
    kept = []
    for glimpse, identity in zip(glimpses, found):
        if identity is not None:
            glimpse.identity = identity
            kept.append(glimpse)
    return kept


# -- what a track does ---------------------------------------------------------------

def stops(track, config=None):
    """Periods of at least ``stop_seconds`` where the person stays in one place."""
    config = config or LinkConfig()
    rows = track.observations
    out, start = [], 0
    while start < len(rows):
        anchor = _feet(rows[start].box)
        height = _height(rows[start].box)
        end = start
        while end + 1 < len(rows) and math.dist(_feet(rows[end + 1].box), anchor) <= config.stop_motion * height:
            end += 1
        if rows[end].t - rows[start].t >= config.stop_seconds:
            boxes = np.array([r.box for r in rows[start:end + 1]])
            out.append({"start": rows[start].t, "end": rows[end].t, "box": [float(v) for v in np.median(boxes, axis=0)]})
            start = end + 1
        else:
            start += 1
    return out


def edge_event(box, size, margin_ratio=0.02):
    width, height = size
    return border_side(box, width, height, margin_ratio * max(width, height))


def summarize(track, size, config=None):
    """Plain facts about a track: when, where it entered and left, where it stopped."""
    config = config or LinkConfig()
    first, last = track.first, track.last
    return {
        "id": track.id,
        "identity": track.identity,
        "first_seen": round(first.t, 2),
        "last_seen": round(last.t, 2),
        "duration": round(track.duration, 2),
        "enters": edge_event(first.box, size),
        "leaves": edge_event(last.box, size),
        "first_box": [round(v, 1) for v in first.box],
        "last_box": [round(v, 1) for v in last.box],
        "stops": [{"start": round(s["start"], 2), "end": round(s["end"], 2), "box": [round(v, 1) for v in s["box"]]}
                  for s in stops(track, config)],
        "observations": len(track.observations),
    }


def stretches(pieces, size, window=None, max_gap=8.0, config=None):
    """One person's pieces (summaries with their "track") as continuous stretches of being in view.

    Each stretch looks like a piece: first_seen, last_seen, enters, leaves, stops and track.
    """
    rows = {}
    for piece in pieces:
        for row in piece["track"]:
            if window and not window[0] - 0.5 <= row[0] <= window[1] + 0.5:
                continue
            kept = rows.get(row[0])
            # The same person detected twice at once: keep the fuller box.
            if kept is None or (row[3] - row[1]) * (row[4] - row[2]) > (kept[3] - kept[1]) * (kept[4] - kept[2]):
                rows[row[0]] = row
    groups = []
    for t in sorted(rows):
        if groups and t - groups[-1][-1][0] <= max_gap:
            groups[-1].append(rows[t])
        else:
            groups.append([rows[t]])
    out = []
    for number, group in enumerate(groups, start=1):
        track = PersonTrack(number, [Observation(0, r[0], tuple(r[1:5]), r[5], 0) for r in group])
        out.append({**summarize(track, size, config), "track": group})
    return out


def best_observation(track, size, limit=1):
    """Large, confident, not cut by the frame edge: the best views to describe the person."""
    def quality(obs):
        cut = edge_event(obs.box, size) is not None
        area = (obs.box[2] - obs.box[0]) * (obs.box[3] - obs.box[1])
        return (not cut, obs.score > 0.6, area * obs.score)

    ranked = sorted(track.observations, key=quality, reverse=True)
    if limit == 1:
        return ranked[0]
    # Spread the views over time.
    chosen = []
    for obs in ranked:
        if all(abs(obs.t - c.t) >= track.duration / (2 * limit) for c in chosen):
            chosen.append(obs)
        if len(chosen) == limit:
            break
    return sorted(chosen, key=lambda o: o.t)
