"""Stage 2: find where objects rest and when each one arrives and leaves.

A *site* is a place in the fixed camera view where the detector repeatedly
finds the queried object. Its timeline is split into *segments* of
unoccluded samples. A new segment starts whenever someone covers the place
(a possible interaction) or its appearance jumps. Objects in a fixed view do
not change state on their own, so each segment has one state:

* a segment where the object is detected often enough holds the object;
* an undetected segment that looks like the neighbouring object segment still
  holds it (the detector simply missed it);
* an undetected segment that looks different from it does not.

Comparisons are always between neighbouring segments and use thresholds
derived from each segment's own consistency, which keeps the method stable
through gradual lighting changes. Runs of object segments become *stays*.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.object_history.appearance import patch, similarity
from src.object_history.geometry import box_area, box_coverage, box_iou, median_box, scale_box

SEEN, PRESENT, OCCLUDED, ABSENT = "seen", "present", "occluded", "absent"


@dataclass
class StayConfig:
    min_score: float = 0.2          # detections considered at all
    link_iou: float = 0.45          # detection-to-site matching while building sites
    site_gap: float = 900.0         # a site closes after this long without detections
    seen_iou: float = 0.4
    min_hits: int = 3
    min_rest_seconds: float = 4.0
    min_peak_score: float = 0.4
    min_area_fraction: float = 0.0004
    occlusion: float = 0.15         # coverage that makes a sample unusable for appearance
    lookback: float = 60.0          # seconds inspected before a site's first detection
    lookahead: float = 120.0        # seconds inspected after a site's last detection
    jump_similarity: float = 0.82   # consecutive samples less similar than this start a new segment
    detection_rate: float = 0.25    # segments detected this often hold the object
    same_margin: float = 0.03       # neighbouring segments within this of their own consistency match
    min_segment: int = 2            # shorter absent segments are treated as noise
    duplicate_iou: float = 0.3


@dataclass
class Stay:
    id: int
    anchor: tuple
    hits: list                       # (sample position, score, box)
    states: dict = field(default_factory=dict)  # sample position -> state
    first: int = 0                   # first sample where the object is seen or present
    last: int = 0                    # last sample where it is seen or present
    before: int | None = None        # last absent sample before ``first`` (None: at video start)
    after: int | None = None         # first absent sample after ``last`` (None: until video end)
    attended: dict = field(default_factory=dict)  # sample position -> a person is next to it
    site: int = 0

    @property
    def peak_score(self):
        return max(score for _, score, _ in self.hits)

    @property
    def mean_score(self):
        return float(np.mean([score for _, score, _ in self.hits]))


@dataclass
class Site:
    id: int
    anchor: tuple
    hits: dict                       # sample position -> (score, box)
    start: int                       # first sample position inspected
    stop: int                        # last sample position inspected
    occluded: dict = field(default_factory=dict)
    patches: dict = field(default_factory=dict)
    near: dict = field(default_factory=dict)
    config: StayConfig = field(default_factory=StayConfig)


def detection_at(sample, anchor, config):
    best = None
    for detection in sample.objects:
        if detection.score < config.min_score:
            continue
        if box_iou(detection.box, anchor) >= config.seen_iou and (best is None or detection.score > best.score):
            best = detection
    return best


def occlusion(scan, sample, box):
    """Fraction of ``box`` hidden behind detected people."""
    union = None
    for position, person in enumerate(sample.people):
        px1, py1, px2, py2 = person.box
        if px2 <= box[0] or px1 >= box[2] or py2 <= box[1] or py1 >= box[3]:
            continue
        mask = scan.mask(sample, "people", position)
        if mask is None:
            continue
        union = mask if union is None else union | mask
    return 0.0 if union is None else box_coverage(box, union, scan.grid)


def person_near(sample, anchor, reach=0.35):
    """A person's (slightly enlarged) box overlaps the object's place."""
    for person in sample.people:
        width, height = person.box[2] - person.box[0], person.box[3] - person.box[1]
        grown = (person.box[0] - reach * width, person.box[1], person.box[2] + reach * width,
                 person.box[3] + 0.1 * height)
        if not (grown[2] <= anchor[0] or grown[0] >= anchor[2] or grown[3] <= anchor[1] or grown[1] >= anchor[3]):
            return True
    return False


def build_sites(scan, config):
    """Group detections by place."""
    groups, open_groups = [], []
    for sample in scan.samples:
        open_groups = [g for g in open_groups if sample.t - scan.samples[g["hits"][-1][0]].t <= config.site_gap]
        detections = [d for d in sample.objects if d.score >= config.min_score]
        pairs = sorted(((box_iou(d.box, g["anchor"]), di, gi) for di, d in enumerate(detections)
                        for gi, g in enumerate(open_groups)), reverse=True)
        used_d, used_g = set(), set()
        for overlap, di, gi in pairs:
            if overlap < config.link_iou or di in used_d or gi in used_g:
                continue
            used_d.add(di)
            used_g.add(gi)
            group = open_groups[gi]
            group["hits"].append((sample.index, detections[di].score, detections[di].box))
            group["anchor"] = median_box([box for _, _, box in group["hits"][-15:]])
        for di, detection in enumerate(detections):
            if di not in used_d:
                group = {"hits": [(sample.index, detection.score, detection.box)], "anchor": detection.box}
                groups.append(group)
                open_groups.append(group)
    minimum = config.min_area_fraction * scan.size[0] * scan.size[1]
    interval = scan.interval
    sites = []
    for group in groups:
        hits = group["hits"]
        anchor = median_box([box for _, _, box in hits])
        if (len(hits) < config.min_hits or max(score for _, score, _ in hits) < config.min_peak_score
                or box_area(anchor) < minimum):
            continue
        start = max(0, hits[0][0] - round(config.lookback / interval))
        stop = min(len(scan.samples) - 1, hits[-1][0] + round(config.lookahead / interval))
        sites.append(Site(len(sites), anchor, {p: (s, b) for p, s, b in hits}, start, stop, config=config))
    return sites


def measure_sites(scan, sites, images, progress=None):
    """One pass over the stored samples: occlusion and appearance at every site."""
    by_sample = {}
    for site in sites:
        for position in range(site.start, site.stop + 1):
            if position not in site.occluded:
                by_sample.setdefault(position, []).append(site)
    total = max(1, len(by_sample))
    for count, position in enumerate(sorted(by_sample), start=1):
        sample = scan.samples[position]
        image = None
        for site in by_sample[position]:
            # Evidence is every detection at the site, not only the ones used to build it.
            found = detection_at(sample, site.anchor, site.config)
            if found is not None:
                site.hits.setdefault(position, (found.score, found.box))
            covered = occlusion(scan, sample, site.anchor)
            site.occluded[position] = covered
            site.near[position] = person_near(sample, site.anchor)
            if covered < 0.5:
                if image is None:
                    image = images(sample)
                site.patches[position] = patch(image, scale_box(site.anchor, scan.store_scale))
        if progress and count % 200 == 0:
            progress("stays", count / total, f"Checked {count}/{total} samples for resting objects")


def _medoid(patches):
    if len(patches) == 1:
        return patches[0], 1.0
    sims = np.array([[similarity(a, b) for b in patches] for a in patches])
    best = int(sims.mean(axis=1).argmax())
    others = np.delete(sims[best], best)
    return patches[best], float(np.median(others))


def segment_site(site, config):
    """Split the site's usable samples into segments of constant state."""
    segments, current, previous = [], [], None
    for position in range(site.start, site.stop + 1):
        if site.occluded.get(position, 1.0) >= config.occlusion or position not in site.patches:
            if current:
                segments.append(current)
                current = []
            previous = None
            continue
        jump = previous is not None and similarity(site.patches[position], site.patches[previous]) < config.jump_similarity
        if jump and current:
            segments.append(current)
            current = []
        current.append(position)
        previous = position
    if current:
        segments.append(current)
    rows = []
    for positions in segments:
        sample_patches = [site.patches[p] for p in positions]
        # Long segments: a spread subset keeps the medoid computation cheap.
        if len(sample_patches) > 25:
            picks = np.linspace(0, len(sample_patches) - 1, 25).round().astype(int)
            sample_patches = [sample_patches[i] for i in picks]
        representative, consistency = _medoid(sample_patches)
        detected = sum(1 for p in positions if p in site.hits)
        rows.append({"positions": positions, "rep": representative, "consistency": consistency,
                     "rate": detected / len(positions), "detected": detected})
    return rows


def label_segments(rows, config):
    """Mark each segment as holding the object (True) or not (False)."""
    def anchored(row):
        return row["rate"] >= config.detection_rate and row["detected"] >= 2 or (
            row["detected"] >= 1 and len(row["positions"]) <= 2)

    def same(a, b):
        return similarity(a["rep"], b["rep"]) >= min(a["consistency"], b["consistency"]) - config.same_margin

    labels = [True if anchored(row) else None for row in rows]
    # Propagate from detected segments to neighbours that look the same, in both directions.
    for order in (range(len(rows)), range(len(rows) - 1, -1, -1)):
        reference = None
        for i in order:
            if labels[i] is True:
                reference = rows[i]
            elif labels[i] is None and reference is not None:
                if same(rows[i], reference):
                    labels[i] = True
                    reference = rows[i]
                else:
                    labels[i] = False
                    reference = None
            elif labels[i] is False:
                reference = None
    labels = [bool(label) for label in labels]
    # A very short undetected segment between two object segments is noise.
    for i in range(1, len(rows) - 1):
        if not labels[i] and labels[i - 1] and labels[i + 1] and len(rows[i]["positions"]) < config.min_segment:
            labels[i] = True
    return labels


def site_stays(scan, site, config):
    rows = segment_site(site, config)
    if not rows:
        return []
    labels = label_segments(rows, config)
    stays = []
    i = 0
    while i < len(rows):
        if not labels[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(rows) and labels[j + 1]:
            j += 1
        first, last = rows[i]["positions"][0], rows[j]["positions"][-1]
        before = rows[i - 1]["positions"][-1] if i > 0 else None
        after = rows[j + 1]["positions"][0] if j + 1 < len(rows) else None
        hits = [(p, *site.hits[p]) for p in sorted(site.hits) if first <= p <= last]
        duration = scan.samples[last].t - scan.samples[first].t
        if hits and len(hits) >= config.min_hits and duration >= config.min_rest_seconds and max(
                score for _, score, _ in hits) >= config.min_peak_score:
            states = {}
            for row, label in zip(rows, labels):
                for p in row["positions"]:
                    states[p] = (SEEN if p in site.hits else PRESENT) if label else ABSENT
            lo = before if before is not None else first
            hi = after if after is not None else last
            for p in range(lo, hi + 1):
                states.setdefault(p, OCCLUDED)
            states = {p: s for p, s in states.items() if lo <= p <= hi}
            stay = Stay(0, median_box([box for _, _, box in hits]), [(p, s, b) for p, s, b in hits],
                        states, first, last, before, after, site=site.id)
            stay.attended = {p: site.near.get(p, False) for p in range(first, last + 1)}
            stays.append(stay)
        i = j + 1
    return stays


def find_stays(scan, config=None, images=None, progress=None):
    """All resting episodes of the queried object in the scan, in time order."""
    config = config or StayConfig()
    images = images or _image_cache(scan)
    sites = build_sites(scan, config)
    measure_sites(scan, sites, images, progress)
    stays = []
    for site in sites:
        site_result = site_stays(scan, site, config)
        # A stay that touches the end of the inspected range has an unknown boundary there:
        # look further until the boundary is found or the video ends.
        for _ in range(8):
            grow_back = site.start > 0 and any(s.before is None for s in site_result)
            grow_ahead = site.stop < len(scan.samples) - 1 and any(s.after is None for s in site_result)
            if not (grow_back or grow_ahead):
                break
            span = round(2 * config.lookahead / scan.interval)
            if grow_back:
                site.start = max(0, site.start - span)
            if grow_ahead:
                site.stop = min(len(scan.samples) - 1, site.stop + span)
            measure_sites(scan, [site], images)
            site_result = site_stays(scan, site, config)
        stays.extend(site_result)
    # Neighbouring sites can describe the same object (e.g. bag vs bag+strap boxes).
    stays.sort(key=lambda s: (-len(s.hits), s.first))
    kept = []
    for stay in stays:
        if any(box_iou(stay.anchor, other.anchor) >= config.duplicate_iou
               and stay.first <= other.last and other.first <= stay.last for other in kept):
            continue
        kept.append(stay)
    kept.sort(key=lambda s: (s.first, s.anchor[0]))
    for number, stay in enumerate(kept, start=1):
        stay.id = number
    return kept


def manual_stay(scan, seconds, box, config=None, images=None):
    """A stay seeded from a user-selected box (processed-image pixels) at a time."""
    config = config or StayConfig()
    images = images or _image_cache(scan)
    sample = scan.nearest(seconds)
    detection = detection_at(sample, box, config)
    anchor = detection.box if detection is not None else tuple(float(v) for v in box)
    hits = {}
    for position, other in enumerate(scan.samples):
        found = detection_at(other, anchor, config)
        if found is not None:
            hits[position] = (found.score, found.box)
    hits[sample.index] = hits.get(sample.index, (1.0, anchor))
    site = Site(-1, anchor, hits, 0, len(scan.samples) - 1, config=config)
    measure_sites(scan, [site], images)
    # The user's selection is ground truth for "object here at this time".
    site.hits.setdefault(sample.index, (1.0, anchor))
    relaxed = StayConfig(**{**config.__dict__, "min_hits": 1, "min_peak_score": 0.0, "min_rest_seconds": 0.0})
    stays = site_stays(scan, site, relaxed)
    chosen = next((s for s in stays if s.first <= sample.index <= s.last), None)
    if chosen is None:
        chosen = Stay(0, anchor, [(sample.index, 1.0, anchor)], {sample.index: SEEN}, sample.index, sample.index,
                      None, None, site=-1)
    chosen.id = 0
    return chosen


def _image_cache(scan, limit=64):
    cache = {}

    def load(sample):
        if sample.index not in cache:
            if len(cache) >= limit:
                cache.pop(next(iter(cache)))
            cache[sample.index] = scan.image(sample)
        return cache[sample.index]

    return load
