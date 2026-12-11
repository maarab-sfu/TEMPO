"""Index a video once: who is in it, what they wear, where they go, and what happens when.

Stages (each one cached in the memory folder, so an interrupted build resumes):
    1. scan     SAM 3.1 finds every person once per second (frames are stored at 640 px)
    2. people   detections are linked into tracks; best views are cropped; clothing colours measured
    3. clip     CLIP embeddings of the person crops and of every stored frame
    4. describe Qwen2.5-VL describes each person from their best view
    5. scenes   Qwen2.5-VL captions one frame every ``scene_seconds``
    6. summary  per-minute summaries and one for the whole video, written from the notes above
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from src.object_history import video as videos
from src.object_history.scan import ScanConfig, load_scan, run_scan
from src.video_memory import colors as colours
from src.video_memory import describe as text
from src.video_memory.people import LinkConfig, best_observation, link_people, summarize

MEMORY_VERSION = 1
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = ROOT / "outputs" / "video_memory"


@dataclass
class MemoryConfig:
    sample_seconds: float = 1.0
    resolution: int = 672          # SAM input size: 94% of the 1008 px person recall at 42% of the cost
    person_threshold: float = 0.4
    scene_seconds: float = 10.0
    minute_seconds: float = 60.0
    views: int = 3                 # crops kept per person
    color_views: int = 8           # observations averaged for clothing colours
    describe_min_seconds: float = 3.0
    max_described: int = 800
    summary_min_seconds: float = 10.0  # people shown in minute notes
    batch: int = 8
    link: LinkConfig = field(default_factory=LinkConfig)

    def scan_config(self):
        return ScanConfig(object_phrase="", sample_seconds=self.sample_seconds, resolution=self.resolution,
                          person_threshold=self.person_threshold)


def _hash(value):
    return hashlib.sha1(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:8]


def _slug(value, limit=40):
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")[:limit] or "x"


def _default_segmenter():
    from src.object_history.segmenter import Sam31Segmenter

    return Sam31Segmenter()  # 1008 px for checks and object history; scans set their own resolution


def _default_vlm():
    from src.reasoning.vlm import VisionLanguageModel

    return VisionLanguageModel()


def _default_clip():
    from src.embeddings.clip_encoder import CLIPEncoder

    return CLIPEncoder()


class Models:
    """Models created on first use. Pass instances or zero-argument factories."""

    def __init__(self, segmenter=None, vlm=None, clip=None):
        self._sources = {"segmenter": segmenter or _default_segmenter, "vlm": vlm or _default_vlm,
                         "clip": clip or _default_clip}
        self._values = {}

    def get(self, name):
        if name not in self._values:
            source = self._sources[name]
            self._values[name] = source() if callable(source) else source
        return self._values[name]


def memory_folder(video_path, cache_dir=DEFAULT_CACHE):
    path = Path(video_path)
    return Path(cache_dir) / f"{_slug(path.stem)}-{videos.fingerprint(path)[:10]}"


def load_memory(folder):
    """The finished memory in ``folder``, or None."""
    path = Path(folder) / "memory.json"
    if not path.is_file():
        return None
    memory = json.loads(path.read_text(encoding="utf-8"))
    if memory.get("version") != MEMORY_VERSION or not memory.get("complete"):
        return None
    memory["folder"] = str(Path(folder))
    return memory


def _write_json(path, value):
    partial = Path(str(path) + ".part")
    partial.write_text(json.dumps(value, indent=1), encoding="utf-8")
    partial.replace(path)


def _read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def build_memory(video_path, cache_dir=DEFAULT_CACHE, config=None, models=None, progress=None):
    """Build (or finish) the memory of one video. Returns the memory folder."""
    config = config or MemoryConfig()
    models = models or Models()
    progress = progress or (lambda *args: None)
    info = videos.probe(video_path)
    folder = memory_folder(info.path, cache_dir)
    folder.mkdir(parents=True, exist_ok=True)
    key = _hash(asdict(config))
    existing = load_memory(folder)
    if existing and existing.get("config_key") == key and existing.get("prompt_version") == text.PROMPT_VERSION:
        return folder
    timings, started = {}, perf_counter()

    mark = perf_counter()
    progress("scan", 0.0, "Finding people in the video")
    scan_settings = config.scan_config()
    scan_dir = folder / f"scan-{_hash(scan_settings.key())}"
    scan = run_scan(info.path, scan_dir, scan_settings, lambda: models.get("segmenter"), progress)
    timings["scan"] = round(perf_counter() - mark, 1)

    mark = perf_counter()
    people, appearance = _people_stage(scan, info, folder, config, key, progress)
    timings["people"] = round(perf_counter() - mark, 1)

    mark = perf_counter()
    _clip_stage(scan, folder, people, key, models, progress)
    timings["clip"] = round(perf_counter() - mark, 1)

    mark = perf_counter()
    _describe_stage(folder, people, config, key, models, progress)
    timings["describe"] = round(perf_counter() - mark, 1)

    mark = perf_counter()
    scenes = _scene_stage(scan, folder, info, config, models, progress)
    timings["scenes"] = round(perf_counter() - mark, 1)

    mark = perf_counter()
    minutes, summary = _summary_stage(folder, info, people, scenes, config, models, progress)
    timings["summary"] = round(perf_counter() - mark, 1)
    timings["total"] = round(perf_counter() - started, 1)

    memory = {
        "version": MEMORY_VERSION, "config_key": key, "prompt_version": text.PROMPT_VERSION, "complete": True,
        "video": str(info.path),
        "fingerprint": videos.fingerprint(info.path), "duration": round(info.duration, 2), "fps": info.fps,
        "size": list(scan.size), "scan": scan_dir.name, "sample_seconds": scan.interval,
        "people": people, "scenes": scenes, "minutes": minutes, "summary": summary, "timings": timings,
        "config": asdict(config),
    }
    _write_json(folder / "memory.json", memory)
    progress("done", 1.0, f"Video memory ready: {len(people)} people, {len(scenes)} scene notes")
    return folder


# -- stages ------------------------------------------------------------------------------

def _people_stage(scan, info, folder, config, key, progress):
    path = folder / "people.json"
    cached = _read_json(path)
    if cached and cached.get("key") == key:
        return cached["people"], np.load(folder / "people_appearance.npy")
    progress("people", 0.0, "Linking people into tracks")
    tracks = link_people(scan, config.link, progress=progress)
    crops = folder / "people"
    crops.mkdir(exist_ok=True)
    people, wanted = [], {}
    for track in tracks:
        summary = summarize(track, scan.size, config.link)
        best = best_observation(track, scan.size, 1)
        spread = best_observation(track, scan.size, config.views) if len(track.observations) > 1 else [best]
        views = [best] + [o for o in spread if o is not best][: config.views - 1]
        summary["views"] = []
        for number, obs in enumerate(views):
            name = f"p{track.id:04d}_{number}.jpg"
            summary["views"].append({"t": round(obs.t, 2), "box": [round(v, 1) for v in obs.box], "crop": name})
            wanted.setdefault(scan.samples[obs.position].frame, []).append((obs.box, crops / name))
        observed = best_observation(track, scan.size, config.color_views) if len(track.observations) > 1 else [best]
        measured = []
        for obs in observed:
            sample = scan.samples[obs.position]
            box = [v * scan.store_scale for v in obs.box]
            measured.append(colours.region_colors(scan.image(sample), box, scan.mask(sample, "people", obs.detection)))
        summary["colors"] = colours.merge_colors(measured)
        summary["track"] = [[round(o.t, 2), *[round(v, 1) for v in o.box], round(o.score, 3)]
                            for o in track.observations]
        people.append(summary)
    progress("people", 0.6, f"Saving views of {len(people)} people")
    for count, (frame, image) in enumerate(videos.iter_frames(info, sorted(wanted), scan.size), start=1):
        for box, target in wanted[frame]:
            videos.write_jpeg(target, text.person_crop(image, box), 90)
        if count % 100 == 0:
            progress("people", 0.6 + 0.4 * count / len(wanted), f"Saved views from {count} of {len(wanted)} frames")
    vectors = [t.descriptor() for t in tracks]
    width = next((len(v) for v in vectors if v is not None), 1)
    appearance = np.stack([np.asarray(v, dtype=np.float32) if v is not None else np.zeros(width, dtype=np.float32)
                           for v in vectors]) if vectors else np.zeros((0, width), dtype=np.float32)
    np.save(folder / "people_appearance.npy", appearance)
    _write_json(path, {"key": key, "people": people})
    return people, appearance


def _clip_stage(scan, folder, people, key, models, progress):
    marker = folder / "clip.json"
    if (_read_json(marker) or {}).get("key") == key:
        return
    progress("clip", 0.0, "Embedding people and frames with CLIP")
    encoder = models.get("clip")
    paths = [str(folder / "people" / view["crop"]) for person in people for view in person["views"]]
    owners = [index for index, person in enumerate(people) for _ in person["views"]]
    people_clip = np.zeros((len(people), 512), dtype=np.float32)
    if paths:
        vectors = encoder.encode_images(paths)
        for index in range(len(people)):
            mean = text.mean_unit(vectors[[i for i, owner in enumerate(owners) if owner == index]])
            if mean is not None:
                people_clip[index] = mean
    np.save(folder / "people_clip.npy", people_clip)
    progress("clip", 0.5, "Embedding frames with CLIP")
    frame_paths = [str(scan.image_path(sample)) for sample in scan.samples]
    frames_clip = encoder.encode_images(frame_paths) if frame_paths else np.zeros((0, 512), dtype=np.float32)
    np.save(folder / "frames_clip.npy", frames_clip.astype(np.float32))
    _write_json(folder / "frames.json", [{"t": s.t, "frame": s.frame} for s in scan.samples])
    _write_json(marker, {"key": key})


def _describe_stage(folder, people, config, key, models, progress):
    path = folder / "descriptions.json"
    stored = _read_json(path, {})
    if "key" not in stored and stored:  # first format: {id: text}, written with the default config
        stored = {"key": key, "items": stored}
    done = stored.get("items", {}) if stored.get("key") == key else {}
    chosen = sorted((p for p in people if p["duration"] >= config.describe_min_seconds),
                    key=lambda p: -p["duration"])[: config.max_described]
    pending = [p for p in chosen if str(p["id"]) not in done]
    if pending:
        vlm = models.get("vlm")
        for start in range(0, len(pending), config.batch):
            batch = pending[start:start + config.batch]
            answers = vlm.answer_images_batch([folder / "people" / p["views"][0]["crop"] for p in batch],
                                              text.PERSON_PROMPT, max_new_tokens=60, system=text.SYSTEM)
            for person, answer in zip(batch, answers):
                done[str(person["id"])] = text.clean(answer)
            _write_json(path, {"key": key, "items": done})
            progress("describe", (start + len(batch)) / len(pending),
                     f"Described {start + len(batch)} of {len(pending)} people")
    for person in people:
        description = done.get(str(person["id"]))
        person["description"] = description
        person["label"] = text.short_label(description) if description else None


def _scene_stage(scan, folder, info, config, models, progress):
    path = folder / "scenes.jsonl"
    rows = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                rows[row["frame"]] = row
            except ValueError:
                break
    times = np.arange(0.0, max(info.duration - 0.5, 0.0) + 1e-6, config.scene_seconds)
    samples = []
    for t in times:
        sample = scan.nearest(float(t))
        if sample.frame not in rows and all(s.frame != sample.frame for s in samples):
            samples.append(sample)
    if samples:
        vlm = models.get("vlm")
        with path.open("a", encoding="utf-8") as stream:
            for start in range(0, len(samples), config.batch):
                batch = samples[start:start + config.batch]
                answers = vlm.answer_images_batch([scan.image_path(s) for s in batch], text.SCENE_PROMPT,
                                                  max_new_tokens=90, system=text.SYSTEM)
                for sample, answer in zip(batch, answers):
                    row = {"t": round(sample.t, 2), "frame": sample.frame,
                           "image": f"{scan.folder.name}/frames/{sample.frame:08d}.jpg", "caption": text.clean(answer)}
                    rows[sample.frame] = row
                    stream.write(json.dumps(row) + "\n")
                stream.flush()
                progress("scenes", (start + len(batch)) / len(samples),
                         f"Described the scene at {text.clock(batch[-1].t)} of {text.clock(info.duration)}")
    return [rows[frame] for frame in sorted(rows)]


def _summary_stage(folder, info, people, scenes, config, models, progress):
    path = folder / "summaries.json"
    cached = _read_json(path, {})
    if cached.get("prompt_version") != text.PROMPT_VERSION:
        cached = {"prompt_version": text.PROMPT_VERSION, "minutes": {}, "video": None}
    notable = [p for p in people if p["duration"] >= config.summary_min_seconds and p.get("label")]
    windows = np.arange(0.0, info.duration, config.minute_seconds)
    minutes = []
    vlm = None
    for number, start in enumerate(windows):
        end = min(info.duration, start + config.minute_seconds)
        key = f"{start:.0f}"
        if key not in cached["minutes"]:
            lines = text.window_notes(scenes, notable, start, end, limit=40)
            if not lines:
                cached["minutes"][key] = "Nothing was recorded in this part of the video."
            else:
                vlm = vlm or models.get("vlm")
                cached["minutes"][key] = text.clean(vlm.answer_text(text.minute_prompt(start, end, lines),
                                                                    max_new_tokens=140), 700)
            _write_json(path, cached)
            progress("summary", (number + 1) / (len(windows) + 1),
                     f"Summarised {text.clock(end)} of {text.clock(info.duration)}")
        minutes.append({"start": round(float(start), 2), "end": round(float(end), 2), "summary": cached["minutes"][key]})
    if not cached.get("video") and minutes:
        vlm = vlm or models.get("vlm")
        cached["video"] = text.clean(vlm.answer_text(text.video_prompt(minutes), max_new_tokens=260), 1500)
        _write_json(path, cached)
    return minutes, cached.get("video")


def open_scan(memory):
    """The people scan behind a memory (stored frames and detections)."""
    return load_scan(Path(memory["folder"]) / memory["scan"])
