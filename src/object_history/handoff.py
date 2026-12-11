"""Stage 3: inspect placements and removals densely to find who handled the object."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path

import cv2
import numpy as np

from src.object_history.appearance import best_similarity, mean_descriptor, patch, person_descriptor
from src.object_history.geometry import (
    border_side, box_area, box_center, box_coverage, box_diagonal, box_iou, center_distance, dilate, expand_box,
)
from src.object_history import video as videos

PLACEMENT, REMOVAL = "placement", "removal"


@dataclass
class HandoffConfig:
    dense_fps: float = 6.0
    pad_seconds: float = 2.0
    max_window: float = 14.0
    person_prompt: str = "person"
    person_threshold: float = 0.4
    contact_dilation: int = 2
    person_link_iou: float = 0.25
    follow_fps: float = 3.0
    follow_seconds: float = 40.0
    settle_seconds: float = 8.0     # stop following someone who has not moved for this long
    min_contact_frames: int = 2
    min_area_ratio: float = 0.2     # tracked object box area relative to the resting box ...
    max_area_ratio: float = 2.5     # ... outside this range the tracker has drifted
    max_lost: int = 3               # implausible tracker boxes in a row before giving up
    hidden: float = 0.15            # people covering this much of the place hide it
    spot_margin: float = 0.02       # similarity difference needed to call the place full or empty
    region: float = 0.5             # the place is grown by this ratio when measuring who covers it


@dataclass
class Frame:
    index: int
    t: float
    image: np.ndarray
    people: list = field(default_factory=list)          # Detection
    person_track: list = field(default_factory=list)    # track id per detection
    object_mask: np.ndarray | None = None
    object_box: tuple | None = None
    object_score: float = -1.0


def window_times(scan, stay, kind, config):
    """Return (start, end, present_time) of the dense window for a boundary."""
    samples = scan.samples
    if kind == REMOVAL:
        present, absent = samples[stay.last].t, samples[stay.after].t
        start = max(present - config.pad_seconds, absent - config.max_window)
        return start, absent + config.pad_seconds, present
    absent, present = samples[stay.before].t, samples[stay.first].t
    end = min(present + config.pad_seconds, absent + config.max_window)
    return absent - config.pad_seconds, end, present


def _link_people(frames, min_iou):
    """Greedy IoU linking of person detections across consecutive dense frames."""
    next_id = 0
    previous = []
    for frame in frames:
        frame.person_track = [None] * len(frame.people)
        pairs = sorted(((box_iou(p.box, q_box), i, tid) for i, p in enumerate(frame.people)
                        for tid, q_box in previous), reverse=True)
        used_i, used_t = set(), set()
        for overlap, i, tid in pairs:
            if overlap < min_iou or i in used_i or tid in used_t:
                continue
            frame.person_track[i] = tid
            used_i.add(i)
            used_t.add(tid)
        for i in range(len(frame.people)):
            if frame.person_track[i] is None:
                frame.person_track[i] = next_id
                next_id += 1
        previous = [(tid, p.box) for tid, p in zip(frame.person_track, frame.people)]


def _displaced(box, anchor):
    return box_iou(box, anchor) < 0.3 or center_distance(box, anchor) > 0.6 * box_diagonal(anchor)


def spot_states(frames, anchor, kind, present_time, absent_time, grid, config, extra_full=(), extra_empty=()):
    """How much each dense frame's view of the place looks like "object there" vs "place empty".

    The references come from the frames the sparse scan already classified: before
    ``present_time``/after ``absent_time`` for a removal and the other way round for a
    placement, plus ``extra_full``/``extra_empty`` patches from the scan's stored frames.
    Returns one value per frame: positive means the object is there, negative means the
    place is empty, None means people hide the place.
    """
    rows = []
    for frame in frames:
        masks = [p.mask for p in frame.people if p.mask is not None]
        hidden = box_coverage(anchor, np.logical_or.reduce(masks), grid) if masks else 0.0
        rows.append((hidden, patch(frame.image, anchor)))

    def references(select):
        pool = sorted((row for row, frame in zip(rows, frames) if select(frame.t)), key=lambda r: r[0])
        clear = [p for hidden, p in pool if hidden < config.hidden]
        return clear or [p for _, p in pool[:2]]

    eps = 1e-6
    if kind == REMOVAL:
        full = references(lambda t: t <= present_time + eps)
        empty = references(lambda t: t >= absent_time - eps)
    else:
        full = references(lambda t: t >= present_time - eps)
        empty = references(lambda t: t <= absent_time + eps)
    full, empty = full + list(extra_full), empty + list(extra_empty)
    if not full or not empty:
        return [None] * len(frames)
    return [None if hidden >= config.hidden else best_similarity(p, full) - best_similarity(p, empty)
            for hidden, p in rows]


def scan_references(scan, stay, kind, count=3, hidden=0.15):
    """Patches of the place from the scan's stored frames: with the object, and empty."""
    from src.object_history.stays import PRESENT, SEEN, occlusion

    box = tuple(v * scan.store_scale for v in stay.anchor)
    visible = [p for p in sorted(stay.states) if stay.states[p] in (SEEN, PRESENT)]
    if kind == REMOVAL:
        full = [p for p in visible if p <= stay.last][-count:]
        candidates = range(stay.after, min(len(scan.samples), stay.after + 4 * count))
    else:
        full = [p for p in visible if p >= stay.first][:count]
        candidates = range(stay.before, max(-1, stay.before - 4 * count), -1)
    empty = [p for p in candidates if occlusion(scan, scan.samples[p], stay.anchor) < hidden][:count]

    def patches(positions):
        out = []
        for position in positions:
            try:
                out.append(patch(scan.image(scan.samples[position]), box))
            except OSError:
                continue  # stored frame missing: fewer references
        return out

    return patches(full), patches(empty)


def change_gap(states, kind, margin):
    """Positions (first, last) bracketing the moment the place changes.

    For a removal: from the last frame that still shows the object to the first frame after it
    that shows the empty place. For a placement: from the last empty view to the first view
    with the object.
    """
    full = [i for i, s in enumerate(states) if s is not None and s > margin]
    empty = [i for i, s in enumerate(states) if s is not None and s < -margin]
    last = len(states) - 1
    before, after = (full, empty) if kind == REMOVAL else (empty, full)
    start = before[-1] if before else 0
    later = [i for i in after if i > start]
    return start, later[0] if later else last


def score_handlers(frames, anchor, grid, gap, size, kind, config):
    """Score every person track as the one who handled the object.

    Three kinds of evidence, strongest first: covering the object's place while it changes
    (``gap``), carrying the tracked object away from (or towards) its place, and touching it.
    """
    width, height = size
    region = expand_box(anchor, config.region, width, height)
    lo, hi = gap
    at_change, contact, carry = {}, {}, {}
    for position, frame in enumerate(frames):
        people = [(p, t) for p, t in zip(frame.people, frame.person_track) if p.mask is not None]
        if not people:
            continue
        if lo <= position <= hi:
            for person, track in people:
                cover = box_coverage(region, person.mask, grid)
                if cover > 0.02:
                    at_change[track] = at_change.get(track, 0.0) + cover
        if frame.object_box is None or frame.object_score <= 0:
            continue
        grown = dilate(frame.object_mask, config.contact_dilation)
        touching = [(int(np.count_nonzero(grown & p.mask)), t) for p, t in people]
        touching = [(overlap, t) for overlap, t in touching if overlap >= 2]
        if not touching:
            continue
        for _, track in touching:
            contact.setdefault(track, []).append(position)
        # A displaced object is carried by the one person holding most of it, and only on
        # the side of the change where it can be moving (after a removal starts, before a
        # placement ends); elsewhere a displaced box is the tracker on something else.
        on_side = position >= lo if kind == REMOVAL else position <= hi
        if on_side and _displaced(frame.object_box, anchor):
            carry.setdefault(max(touching)[1], []).append(position)
    span = hi - lo + 1
    scores = {}
    for track in set(at_change) | set(carry) | set(contact):
        scores[track] = (2.0 * at_change.get(track, 0.0) / span + 0.3 * min(len(carry.get(track, [])), 5)
                         + 0.02 * len(contact.get(track, [])) + 0.5 * _travel(frames, track, anchor, gap, kind))
    return scores, contact, carry, at_change


def _travel(frames, track, anchor, gap, kind):
    """How far (in body heights) a person walks away after a removal, or came from before a
    placement. Someone sitting next to the object all along scores 0."""
    rows = list(_track_boxes(frames, track))
    inside = [box.box for position, box in rows if gap[0] <= position <= gap[1]]
    if not inside:
        return 0.0
    nearest = min(center_distance(box, anchor) for box in inside)
    edge = rows[-1][1].box if kind == REMOVAL else rows[0][1].box
    height = max(1.0, edge[3] - edge[1])
    return float(np.clip((center_distance(edge, anchor) - nearest) / height, 0.0, 1.0))


def _track_boxes(frames, track):
    for position, frame in enumerate(frames):
        for person, tid in zip(frame.people, frame.person_track):
            if tid == track:
                yield position, person


class _Runner:
    """Decode, encode, detect and track over a list of frame indices."""

    def __init__(self, segmenter, info, size, grid, config):
        self.segmenter, self.info, self.size, self.grid, self.config = segmenter, info, size, grid, config

    def indices(self, start, end, fps):
        step = max(1, round(self.info.fps / fps))
        first, last = self.info.frame_at(max(0.0, start)), self.info.frame_at(min(self.info.duration, end))
        return list(range(first, last + 1, step))

    def decode(self, indices):
        frames = videos.read_frames(self.info, indices, self.size)
        return [Frame(i, self.info.time_of(i), frames[i]) for i in sorted(frames)]

    def encode(self, frame):
        return self.segmenter.encode(frame.image)

    def people(self, encoding):
        return self.segmenter.detect(encoding, self.config.person_prompt, self.config.person_threshold,
                                     self.size, self.grid)


def plausible(box, anchor, config):
    """A tracked box much larger or smaller than the resting object means the tracker drifted."""
    if box is None:
        return False
    ratio = box_area(box) / max(1.0, box_area(anchor))
    return config.min_area_ratio <= ratio <= config.max_area_ratio


def _track_pass(segmenter, runner, seed_encoding, anchor, frames, config):
    """Track the object from the seed through ``frames`` (already in tracking order)."""
    size, grid = runner.size, runner.grid
    state, _ = segmenter.start_track(seed_encoding, [anchor], size, grid)
    lost = 0
    for frame in frames:
        encoding = runner.encode(frame)
        frame.people = runner.people(encoding)
        if lost >= config.max_lost:
            continue  # the object is gone or the tracker drifted; keep collecting people
        (mask, box, score), = segmenter.step_track(state, encoding, size, grid)
        if box is None or score <= 0:
            continue  # hidden or gone; the tracker may pick it up again (e.g. once it is carried clear)
        if not plausible(box, anchor, config):
            lost += 1  # drifted onto something larger or smaller (the bench, a hand)
            continue
        lost = 0
        frame.object_mask, frame.object_box, frame.object_score = mask, box, score


def analyze_boundary(scan, stay, kind, segmenter, info, config=None):
    """Dense look at one placement or removal. Returns a plain dict."""
    config = config or HandoffConfig()
    size, grid = scan.size, scan.grid
    runner = _Runner(segmenter, info, size, grid, config)
    start, end, present_time = window_times(scan, stay, kind, config)
    frames = runner.decode(runner.indices(start, end, config.dense_fps))
    if not frames:
        return {"kind": kind, "status": "decode_error", "window": [start, end]}
    # Seed the tracker where the object is known to rest, then track in both directions:
    # towards the change (the object leaves or arrives) and away from it (hands withdrawing
    # after a placement, someone reaching in before a removal).
    seed = min(frames, key=lambda f: abs(f.t - present_time))
    encoding = runner.encode(seed)
    seed.people = runner.people(encoding)
    _, masks = segmenter.start_track(encoding, [stay.anchor], size, grid)
    seed.object_mask, seed.object_box, seed.object_score = masks[0], stay.anchor, 1.0
    later = [f for f in frames if f.t > seed.t]
    earlier = [f for f in frames if f.t < seed.t][::-1]
    _track_pass(segmenter, runner, encoding, stay.anchor, later, config)
    _track_pass(segmenter, runner, encoding, stay.anchor, earlier, config)
    del encoding
    frames.sort(key=lambda f: f.index)
    _link_people(frames, config.person_link_iou)
    absent_time = scan.samples[stay.after if kind == REMOVAL else stay.before].t
    extra_full, extra_empty = scan_references(scan, stay, kind)
    states = spot_states(frames, stay.anchor, kind, present_time, absent_time, grid, config,
                         extra_full, extra_empty)
    gap = change_gap(states, kind, config.spot_margin)
    scores, contact, carry, at_change = score_handlers(frames, stay.anchor, grid, gap, size, kind, config)
    # The window must show both sides of the change; otherwise it happened while the place
    # was hidden (or before the window) and nobody in the window can be blamed for it.
    full_seen = any(s is not None and s > config.spot_margin for s in states)
    empty_seen = any(s is not None and s < -config.spot_margin for s in states)
    observed = full_seen and empty_seen

    result = {
        "kind": kind, "window": [frames[0].t, frames[-1].t], "dense_fps": config.dense_fps,
        "frames_analyzed": len(frames), "status": "no_handler" if observed else "change_not_observed",
        "change": [round(frames[gap[0]].t, 2), round(frames[gap[1]].t, 2)] if observed else None,
        "candidates": sorted(({"track": t, "score": round(s, 3),
                               "at_change": round(at_change.get(t, 0.0), 2),
                               "contact_frames": len(contact.get(t, [])),
                               "carry_frames": len(carry.get(t, []))} for t, s in scores.items()),
                             key=lambda c: -c["score"]),
    }
    if scores and observed:
        best = max(scores, key=scores.get)
        total = sum(scores.values())
        evidence = at_change.get(best, 0.0) > 0 or carry.get(best) or \
            len(contact.get(best, [])) >= config.min_contact_frames
        if evidence:
            result.update(status="handler_found", handler_track=best,
                          confidence=round(scores[best] / total, 3) if total else 0.0,
                          carried=len(carry.get(best, [])) > 0)
    result["_frames"] = frames
    result["_contact"] = contact
    result["_carry"] = carry
    result["_gap"] = gap
    result["_states"] = states
    return result


def follow_person(segmenter, info, size, grid, start_frame, box, direction, config, extra_boxes=()):
    """Track a person (and optionally the object) forward or backward in time.

    Returns per-step records and how the track ended.
    """
    runner = _Runner(segmenter, info, size, grid, config)
    if direction > 0:
        indices = runner.indices(start_frame.t, start_frame.t + config.follow_seconds, config.follow_fps)
    else:
        indices = runner.indices(start_frame.t - config.follow_seconds, start_frame.t, config.follow_fps)[::-1]
    indices = [i for i in indices if i != start_frame.index]
    state, _ = segmenter.start_track(runner.encode(start_frame), [box, *extra_boxes], size, grid)
    width, height = size
    margin = 0.02 * max(width, height)
    steps, lost, last_box, last_t = [], 0, box, start_frame.t
    ending = "follow_limit"
    descriptors, centers = [], []
    for index, image in videos.iter_frames(info, indices, size):
        frame = Frame(index, info.time_of(index), image)
        tracked = segmenter.step_track(state, runner.encode(frame), size, grid)
        (mask, person_box, score) = tracked[0]
        record = {"frame": index, "t": round(frame.t, 3), "box": person_box, "score": round(score, 3)}
        if extra_boxes:
            record["object_box"] = tracked[1][1]
        steps.append(record)
        if person_box is None:
            lost += 1
            if lost >= 2:
                side = border_side(last_box, width, height, margin * 3)
                ending = f"left_view_{side}" if side else "lost_in_view"
                break
            continue
        lost = 0
        last_box, last_t = person_box, frame.t
        if len(descriptors) < 6 and border_side(person_box, width, height, margin) is None:
            descriptors.append(person_descriptor(image, person_box, mask))
        centers.append((frame.t, box_center(person_box), person_box[3] - person_box[1]))
        recent = [c for c in centers if abs(frame.t - c[0]) <= config.settle_seconds]
        if abs(frame.t - centers[0][0]) >= config.settle_seconds and all(
                math.dist(c[1], centers[-1][1]) <= 0.15 * centers[-1][2] for c in recent):
            ending = "stays_in_view"  # sat down or stands still: nothing more to learn
            break
    return {"direction": "forward" if direction > 0 else "backward", "ending": ending,
            "last_seen_t": round(last_t, 3), "last_box": last_box, "steps": steps,
            "descriptor": mean_descriptor(descriptors)}


def handler_profile(analysis):
    """Descriptor, best crop and first/last frames of the handler inside the window."""
    frames = analysis["_frames"]
    track = analysis["handler_track"]
    rows = list(_track_boxes(frames, track))
    descriptors, best = [], None
    width, height = frames[0].image.shape[1], frames[0].image.shape[0]
    margin = 0.02 * max(width, height)
    for position, person in rows:
        if border_side(person.box, width, height, margin) is None:
            mask = None if person.mask is None else person.mask
            descriptors.append(person_descriptor(frames[position].image, person.box, mask))
            area = (person.box[2] - person.box[0]) * (person.box[3] - person.box[1])
            if best is None or area > best[0]:
                best = (area, position, person)
    if best is None and rows:
        position, person = rows[len(rows) // 2]
        best = (0, position, person)
    return {
        "descriptor": mean_descriptor(descriptors),
        "best": None if best is None else (best[1], best[2]),
        "first": rows[0] if rows else None,
        "last": rows[-1] if rows else None,
    }


def evidence_frames(analysis, anchor):
    """Pick (label, frame position) pairs that show the handling."""
    frames = analysis["_frames"]
    if analysis.get("status") == "change_not_observed":
        return [("start of the inspected window", 0), ("end of the inspected window", len(frames) - 1)]
    track = analysis.get("handler_track")
    lo, hi = analysis.get("_gap", (0, len(frames) - 1))
    carry = analysis["_carry"].get(track, [])
    present = [p for p in range(lo, hi + 1) if track is not None and track in frames[p].person_track]
    middle = present[len(present) // 2] if present else None
    chosen = []
    if analysis["kind"] == REMOVAL:
        chosen.append(("object still in place", lo))
        if middle is not None:
            chosen.append(("handler at the object", middle))
        if carry:
            chosen.append(("handler carries the object", carry[len(carry) // 2]))
        chosen.append(("place now empty", hi))
    else:
        chosen.append(("place still empty", lo))
        if carry:
            chosen.append(("handler brings the object", carry[len(carry) // 2]))
        if middle is not None:
            chosen.append(("handler at the place", middle))
        chosen.append(("object now in place", hi))
    unique, seen = [], set()
    for label, position in chosen:
        if position not in seen:
            seen.add(position)
            unique.append((label, position))
    return sorted(unique, key=lambda item: item[1])


COLORS = {"object": (255, 40, 200), "place": (255, 255, 255), "handler": (60, 220, 60), "other": (0, 200, 255)}


def draw(image, t, anchor=None, object_box=None, handler_box=None, label=None, others=()):
    canvas = image.copy()
    if anchor is not None:
        x1, y1, x2, y2 = (int(round(v)) for v in anchor)
        for x in range(x1, x2, 8):
            cv2.line(canvas, (x, y1), (min(x + 4, x2), y1), COLORS["place"], 1)
            cv2.line(canvas, (x, y2), (min(x + 4, x2), y2), COLORS["place"], 1)
        for y in range(y1, y2, 8):
            cv2.line(canvas, (x1, y), (x1, min(y + 4, y2)), COLORS["place"], 1)
            cv2.line(canvas, (x2, y), (x2, min(y + 4, y2)), COLORS["place"], 1)
    for box in others:
        cv2.rectangle(canvas, *_corners(box), COLORS["other"], 1)
    if object_box is not None:
        cv2.rectangle(canvas, *_corners(object_box), COLORS["object"], 2)
    if handler_box is not None:
        cv2.rectangle(canvas, *_corners(handler_box), COLORS["handler"], 2)
    text = f"{_clock(t)}" + (f"  {label}" if label else "")
    cv2.putText(canvas, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(canvas, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def crop(image, box, pad=0.15, min_side=96):
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = int(max(0, x1 - dx)), int(max(0, y1 - dy))
    x2, y2 = int(min(width, x2 + dx)), int(min(height, y2 + dy))
    out = image[y1:max(y2, y1 + 2), x1:max(x2, x1 + 2)]
    if min(out.shape[:2]) < min_side:
        scale = min_side / max(1, min(out.shape[:2]))
        out = cv2.resize(out, (round(out.shape[1] * scale), round(out.shape[0] * scale)),
                         interpolation=cv2.INTER_CUBIC)
    return out


def _corners(box):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    return (x1, y1), (x2, y2)


def _clock(seconds):
    minutes, secs = divmod(max(0.0, seconds), 60)
    return f"{int(minutes):02d}:{secs:04.1f}"


def save(path, image):
    videos.write_jpeg(Path(path), image, 88)
    return Path(path)


def center_of(box):
    return box_center(box)


def frames_distance(a, b):
    return math.hypot(*(np.subtract(box_center(a), box_center(b))))
