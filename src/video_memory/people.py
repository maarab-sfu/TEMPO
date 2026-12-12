"""Link per-second person detections into tracks, decide which tracks are one person, and summarise them."""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.object_history.appearance import mean_descriptor, person_descriptor
from src.object_history.geometry import border_side, box_center, box_iou
from src.video_memory.identity import IdentityConfig, cut_points, join, view_quality, views_of


@dataclass
class LinkConfig:
    min_score: float = 0.4
    max_gap: float = 3.0            # seconds a track survives without a detection
    gate: float = 0.6               # max predicted-centre error, in person heights, plus ...
    gate_per_second: float = 0.6    # ... this much per second since the last detection
    min_appearance: float = 0.8     # clothing similarity needed to link at all
    size_ratio: float = 1.6         # max height change between linked detections
    merge_gap: float = 30.0         # tracklets this close in time may be the same person ...
    merge_appearance: float = 0.88  # ... if they look this alike ...
    merge_speed: float = 1.2        # ... and the jump needs at most this many heights per second
    min_track_seconds: float = 2.0  # shorter tracks are dropped as detector noise
    stop_seconds: float = 5.0       # standing still this long counts as a stop
    stop_motion: float = 0.35       # "still" = feet move less than this many heights


@dataclass
class Observation:
    position: int          # sample position in the scan
    t: float
    box: tuple             # processing-image pixels
    score: float
    detection: int         # index into the sample's people list
    descriptor: np.ndarray | None = None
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

    def descriptor(self, limit=12):
        rows = sorted((o for o in self.observations if o.descriptor is not None), key=lambda o: -o.score)
        return mean_descriptor([o.descriptor for o in rows[:limit]])


def _height(box):
    return max(1.0, box[3] - box[1])


def _feet(box):
    return ((box[0] + box[2]) / 2, box[3])


class _Active:
    def __init__(self, track):
        self.track = track
        self.recent = []  # recent descriptors

    def predict(self, t):
        rows = self.track.observations[-3:]
        last = rows[-1]
        if len(rows) < 2:
            return box_center(last.box)
        first = rows[0]
        dt = max(1e-3, last.t - first.t)
        (x0, y0), (x1, y1) = box_center(first.box), box_center(last.box)
        vx, vy = (x1 - x0) / dt, (y1 - y0) / dt
        limit = 1.2 * _height(last.box)  # walking speed bound, heights per second
        speed = math.hypot(vx, vy)
        if speed > limit:
            vx, vy = vx * limit / speed, vy * limit / speed
        gap = t - last.t
        return x1 + vx * gap, y1 + vy * gap

    def appearance(self):
        return mean_descriptor(self.recent[-6:])


def detection_descriptors(scan, sample, images):
    """Clothing descriptors of every person in a sample (stored frames, grid masks)."""
    image = images(sample)
    scale = scan.store_scale
    out = []
    for position, person in enumerate(sample.people):
        box = tuple(v * scale for v in person.box)
        mask = scan.mask(sample, "people", position)
        out.append(person_descriptor(image, box, mask) if image is not None else None)
    return out


def link_people(scan, config=None, images=None, progress=None, vectors=None, identity=None):
    """Greedy-optimal frame-to-frame linking, then merging of tracklets split by occlusion.

    ``vectors`` maps (sample index, detection index) to a re-identification vector. With it, tracks
    are cut where the person changes and tracks of the same person get the same ``identity``.
    """
    config = config or LinkConfig()
    images = images or (lambda sample: scan.image(sample))
    tracks, active, next_id = [], [], 1
    total = len(scan.samples)
    for number, sample in enumerate(scan.samples):
        keep = [i for i, p in enumerate(sample.people) if p.score >= config.min_score]
        descriptors = detection_descriptors(scan, sample, images) if keep else []
        observations = [Observation(sample.index, sample.t, tuple(sample.people[i].box), sample.people[i].score, i,
                                    descriptors[i], (vectors or {}).get((sample.index, i))) for i in keep]
        active = [a for a in active if sample.t - a.track.last.t <= config.max_gap]
        cost = np.full((len(active), len(observations)), np.inf)
        for r, item in enumerate(active):
            predicted = item.predict(sample.t)
            last = item.track.last
            gap = sample.t - last.t
            appearance = item.appearance()
            for c, obs in enumerate(observations):
                height = max(_height(obs.box), _height(last.box))
                ratio = _height(obs.box) / _height(last.box)
                if not 1 / config.size_ratio <= ratio <= config.size_ratio:
                    continue
                centre = box_center(obs.box)
                error = math.hypot(centre[0] - predicted[0], centre[1] - predicted[1]) / height
                if error > config.gate + config.gate_per_second * gap:
                    continue
                similar = 0.5 if appearance is None or obs.descriptor is None else float(appearance @ obs.descriptor)
                if similar < config.min_appearance:
                    continue
                overlap = box_iou(last.box, obs.box)
                cost[r, c] = error + 1.5 * (1 - similar) + 0.5 * (1 - overlap)
        matched = set()
        if active and observations:
            finite = np.where(np.isfinite(cost), cost, 1e6)
            for r, c in zip(*linear_sum_assignment(finite)):
                if np.isfinite(cost[r, c]):
                    active[r].track.observations.append(observations[c])
                    if observations[c].descriptor is not None:
                        active[r].recent.append(observations[c].descriptor)
                    matched.add(c)
        for c, obs in enumerate(observations):
            if c in matched:
                continue
            track = PersonTrack(next_id, [obs])
            next_id += 1
            tracks.append(track)
            item = _Active(track)
            if obs.descriptor is not None:
                item.recent.append(obs.descriptor)
            active.append(item)
        if progress and number % 50 == 0:
            progress("people", number / total, f"Linking people: {sample.t:.0f}s")
    tracks = merge_tracklets(tracks, config)
    if vectors:
        identity = identity or IdentityConfig()
        tracks = [piece for track in tracks for piece in split_track(track, identity)]
    tracks = sorted((t for t in tracks if t.duration >= config.min_track_seconds), key=lambda t: t.first.t)
    for number, track in enumerate(tracks, start=1):
        track.id = track.identity = number
    if vectors:
        assign_identities(tracks, scan.size, identity)
    return tracks


def split_track(track, config):
    """Cut a track wherever the linker jumped to somebody else."""
    rows = track.observations
    if any(o.vector is None for o in rows):
        return [track]
    edges = [0, *cut_points(np.stack([o.vector for o in rows]), config), len(rows)]
    return [PersonTrack(track.id, rows[a:b]) for a, b in zip(edges, edges[1:])]


def assign_identities(tracks, size, config):
    """Give all tracks of one person the same number, counted in order of first appearance."""
    known = [t for t in tracks if all(o.vector is not None for o in t.observations)]
    pieces = []
    for track in known:
        rows = track.observations
        quality = view_quality([o.box for o in rows], size) * np.array([o.score for o in rows])
        pieces.append({"views": views_of(np.stack([o.vector for o in rows]), quality, config),
                       "boxes": {o.position: o.box for o in rows}})
    first = {}
    for track, group in zip(known, join(pieces, config)):
        track.identity = first.setdefault(group, track.id)  # tracks are sorted by first appearance
    numbers = {old: new for new, old in enumerate(sorted({t.identity for t in tracks}), start=1)}
    for track in tracks:
        track.identity = numbers[track.identity]


def merge_tracklets(tracks, config):
    """Join a track that ends with one that starts soon after, nearby, looking alike."""
    import bisect

    tracks = sorted(tracks, key=lambda t: t.first.t)
    descriptors = {id(t): t.descriptor() for t in tracks}
    merged = True
    while merged:
        merged = False
        candidates = []
        tracks.sort(key=lambda t: t.first.t)
        starts = [t.first.t for t in tracks]
        for a in tracks:
            lo = bisect.bisect_right(starts, a.last.t)
            hi = bisect.bisect_right(starts, a.last.t + config.merge_gap)
            for b in tracks[lo:hi]:
                gap = b.first.t - a.last.t
                if not 0 < gap <= config.merge_gap:
                    continue
                da, db = descriptors[id(a)], descriptors[id(b)]
                if da is None or db is None:
                    continue
                similar = float(da @ db)
                if similar < config.merge_appearance:
                    continue
                height = max(_height(a.last.box), _height(b.first.box))
                jump = math.dist(_feet(a.last.box), _feet(b.first.box)) / height
                if jump > 1.0 + config.merge_speed * gap:
                    continue
                candidates.append((similar - 0.02 * jump, a, b))
        used = set()
        for _, a, b in sorted(candidates, key=lambda c: -c[0]):
            if id(a) in used or id(b) in used:
                continue
            used.update((id(a), id(b)))
            a.observations.extend(b.observations)
            tracks.remove(b)
            descriptors[id(a)] = a.descriptor()
            merged = True
    return tracks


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
