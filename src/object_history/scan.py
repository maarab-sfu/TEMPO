"""Stage 1: sample a long video and detect the queried object and people."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from src.object_history.geometry import box_iou, rle_decode, rle_encode
from src.object_history.segmenter import Detection
from src.object_history import video as videos

SCAN_VERSION = 1


@dataclass
class ScanConfig:
    object_phrase: str
    sample_seconds: float = 1.0
    resolution: int = 1008
    max_side: int = 1280
    store_side: int = 640
    grid: float = 0.25
    object_threshold: float = 0.2
    person_threshold: float = 0.4
    person_prompt: str = "person"
    start: float = 0.0
    stop: float | None = None

    def key(self):
        return {k: v for k, v in asdict(self).items()}


@dataclass
class Sample:
    index: int
    frame: int
    t: float
    objects: list
    people: list
    _decoded: dict = field(default_factory=dict, repr=False)


@dataclass
class ScanData:
    folder: Path
    meta: dict
    samples: list

    @property
    def size(self):
        return tuple(self.meta["processing_size"])

    @property
    def grid(self):
        return self.meta["config"]["grid"]

    @property
    def grid_shape(self):
        return tuple(self.meta["grid_shape"])

    @property
    def store_scale(self):
        return self.meta["store_size"][0] / self.meta["processing_size"][0]

    @property
    def interval(self):
        return self.meta["config"]["sample_seconds"]

    def image_path(self, sample):
        return self.folder / "frames" / f"{sample.frame:08d}.jpg"

    def image(self, sample):
        return videos.read_image(self.image_path(sample))

    def mask(self, sample, kind, position):
        key = (kind, position)
        if key not in sample._decoded:
            runs = getattr(sample, kind)[position].mask
            sample._decoded[key] = rle_decode(runs, self.grid_shape) if runs is not None else None
        return sample._decoded[key]

    def nearest(self, seconds):
        times = [sample.t for sample in self.samples]
        position = int(np.searchsorted(times, seconds))
        candidates = [p for p in (position - 1, position) if 0 <= p < len(self.samples)]
        return self.samples[min(candidates, key=lambda p: abs(self.samples[p].t - seconds))]


def _row(sample_index, frame, seconds, objects, people):
    def pack(detection):
        return {"box": [round(v, 1) for v in detection.box], "score": round(detection.score, 4),
                "rle": rle_encode(detection.mask) if detection.mask is not None else None}

    return {"i": sample_index, "frame": frame, "t": round(seconds, 4),
            "objects": [pack(d) for d in objects], "people": [pack(d) for d in people]}


def _parse(row):
    def unpack(item):
        return Detection(tuple(item["box"]), item["score"], item.get("rle"))

    return Sample(row["i"], row["frame"], row["t"],
                  [unpack(item) for item in row["objects"]], [unpack(item) for item in row["people"]])


def load_scan(folder):
    folder = Path(folder)
    meta = json.loads((folder / "scan.json").read_text(encoding="utf-8"))
    samples = [_parse(row) for row in _read_rows(folder / "samples.jsonl")]
    for position, sample in enumerate(samples):
        sample.index = position
    return ScanData(folder, meta, samples)


def _read_rows(path):
    rows = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                break  # a partially written final line from an interrupted run
    return rows


PERSON_WORDS = {
    "person", "people", "man", "men", "woman", "women", "guy", "guys", "girl", "girls", "boy", "boys", "lady",
    "ladies", "female", "male", "kid", "kids", "child", "children", "adult", "pedestrian", "someone", "somebody",
    "gentleman", "worker", "officer", "passenger", "customer", "teenager", "student",
}


def is_person_phrase(phrase):
    """True when the phrase names a person ("female in blue top"), not an object."""
    return any(word in PERSON_WORDS for word in re.findall(r"[a-z]+", phrase.lower()))


def suppress_people_overlaps(objects, people, max_overlap=0.85):
    """Drop object detections that are really a whole person (e.g. "bag" on a coat)."""
    return [o for o in objects if not any(box_iou(o.box, p.box) >= max_overlap for p in people)]


def run_scan(video_path, folder, config, segmenter_factory, progress=None):
    """Scan the video, resuming from an interrupted run with the same settings."""
    folder = Path(folder)
    info = videos.probe(video_path)
    size = videos.processing_size(info, config.max_side)
    store = videos.processing_size(info, config.store_side)
    grid_shape = (max(1, round(size[1] * config.grid)), max(1, round(size[0] * config.grid)))
    meta = {
        "version": SCAN_VERSION, "video": str(info.path), "fingerprint": videos.fingerprint(info.path),
        "fps": info.fps, "frame_count": info.frame_count, "duration": info.duration,
        "source_size": [info.width, info.height], "processing_size": list(size),
        "store_size": list(store), "grid_shape": list(grid_shape), "config": config.key(),
    }
    folder.mkdir(parents=True, exist_ok=True)
    meta_path = folder / "scan.json"
    rows_path = folder / "samples.jsonl"
    if meta_path.is_file():
        previous = json.loads(meta_path.read_text(encoding="utf-8"))
        same = {k: previous.get(k) for k in ("version", "fingerprint", "config")} == {
            k: meta[k] for k in ("version", "fingerprint", "config")}
        if not same:
            raise ValueError(f"{folder} holds a scan with different settings or video; use a new folder.")
        if previous.get("complete"):
            return load_scan(folder)
    rows = _read_rows(rows_path)
    indices = videos.sample_indices(info, config.sample_seconds, config.start, config.stop)
    done = {row["frame"] for row in rows}
    pending = [index for index in indices if index not in done]
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with rows_path.open("w", encoding="utf-8") as stream:  # rewrite without a torn last line
        for row in rows:
            stream.write(json.dumps(row) + "\n")

    started = perf_counter()
    if pending:
        segmenter = segmenter_factory()
        resolution = getattr(segmenter, "resolution", None)
        if resolution is not None:
            segmenter.resolution = config.resolution  # the scan's own setting; restored below
        number = {index: position for position, index in enumerate(indices)}
        try:
            _scan_frames(info, pending, size, store, number, segmenter, config, folder, rows_path, progress,
                         len(done), len(indices), started)
        finally:
            if resolution is not None:
                segmenter.resolution = resolution
    rows = sorted(_read_rows(rows_path), key=lambda row: row["frame"])
    with rows_path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    meta["complete"] = True
    meta["samples"] = len(rows)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return load_scan(folder)


def _scan_frames(info, pending, size, store, number, segmenter, config, folder, rows_path, progress, done, total,
                 started):
    """Detect people (and the object, if a phrase is set) on each pending frame."""
    phrase = config.object_phrase.strip()
    with rows_path.open("a", encoding="utf-8") as stream:
        for count, (frame, image) in enumerate(videos.iter_frames(info, pending, size), start=1):
            encoding = segmenter.encode(image)
            people = segmenter.detect(encoding, config.person_prompt, config.person_threshold, size, config.grid)
            objects = []
            if phrase:
                objects = segmenter.detect(encoding, phrase, config.object_threshold, size, config.grid)
                if not is_person_phrase(phrase):
                    objects = suppress_people_overlaps(objects, people)
            videos.write_jpeg(folder / "frames" / f"{frame:08d}.jpg", videos.resize(image, store), 82)
            stream.write(json.dumps(_row(number[frame], frame, info.time_of(frame), objects, people)) + "\n")
            if count % 10 == 0:
                stream.flush()
            if progress:
                elapsed = perf_counter() - started
                progress("scan", (done + count) / total,
                         f"Scanned {info.time_of(frame):.0f}s of {info.duration:.0f}s "
                         f"({count / max(elapsed, 1e-6):.1f} samples/s)")
