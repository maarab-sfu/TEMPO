"""Index a video once: who is in it, what they wear, where they go, and what happens when.

Stages (each one cached in the memory folder, so an interrupted build resumes):
    1. scan     SAM 3.1 finds every person once per second (frames are stored at 640 px)
    2. people   OSNet fingerprints every detection; detections are linked into tracks; Qwen2.5-VL checks
                telling details (sleeves, headgear, hair) of each; tracks of the same person get one
                identity; best views are cropped; clothing colours measured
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
import shutil
from time import perf_counter

import numpy as np

from src.object_history import video as videos
from src.object_history.scan import ScanConfig, load_scan, run_scan
from src.video_memory import colors as colours
from src.video_memory import describe as text
from src.video_memory import looks as details
from src.video_memory.identity import IdentityConfig
from src.video_memory.people import (LinkConfig, assign_identities, best_observation, link_pieces,
                                     recognise_glimpses, stretches, summarize)

MEMORY_VERSION = 5  # 2: tracks carry an identity; 4: telling details; 5: glimpses of known people are kept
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
    identity: IdentityConfig = field(default_factory=IdentityConfig)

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


def _default_reid():
    from src.video_memory.reid import PersonReID

    return PersonReID()


def _default_actions():
    """The recogniser of short actions, or None if it was not trained on this computer: it is optional."""
    from src.video_memory.actions import WEIGHTS, ActionRecogniser

    return ActionRecogniser() if WEIGHTS.is_file() else None


class Models:
    """Models created on first use. Pass instances or zero-argument factories."""

    def __init__(self, segmenter=None, vlm=None, clip=None, reid=None, actions=None):
        self._sources = {"segmenter": segmenter or _default_segmenter, "vlm": vlm or _default_vlm,
                         "clip": clip or _default_clip, "reid": reid or _default_reid,
                         "actions": actions or _default_actions}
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
    people = _people_stage(scan, info, folder, config, key, models, progress)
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
    minutes, summary = _summary_stage(folder, info, scan.size, people, scenes, config, models, progress)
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
    progress("done", 1.0, f"Video memory ready: {count_people(people)} people, {len(scenes)} scene notes")
    return folder


def count_people(people):
    return len({p["identity"] for p in people})


# -- stages ------------------------------------------------------------------------------

def _fingerprints(scan, info, folder, config, models, progress):
    """{(sample index, detection index): re-identification vector} for every confident detection."""
    path = folder / "reid.npz"
    key = f"{scan.folder.name}:{config.link.min_score}"
    if path.is_file():
        with np.load(path) as stored:
            if str(stored["key"]) == key:
                return {tuple(k): v for k, v in zip(stored["rows"].tolist(), stored["vectors"].astype(np.float32))}
    by_frame = {s.frame: s for s in scan.samples if any(p.score >= config.link.min_score for p in s.people)}
    rows, vectors, crops = [], [], []
    encoder = models.get("reid") if by_frame else None
    for count, (frame, image) in enumerate(videos.iter_frames(info, sorted(by_frame), scan.size), start=1):
        sample = by_frame[frame]
        for index, person in enumerate(sample.people):
            if person.score < config.link.min_score:
                continue
            x1, y1, x2, y2 = (max(0, int(round(v))) for v in person.box)
            crop = image[y1:max(y2, y1 + 2), x1:max(x2, x1 + 2)]
            rows.append((sample.index, index))
            crops.append(crop.copy() if crop.size else np.zeros((2, 2, 3), np.uint8))
        if len(crops) >= 256:
            vectors.append(encoder.encode(crops))
            crops = []
            progress("people", 0.4 * count / len(by_frame), f"Recognising people: frame {count} of {len(by_frame)}")
    if crops:
        vectors.append(encoder.encode(crops))
    if not rows:
        return {}
    vectors = np.concatenate(vectors).astype(np.float32)
    np.savez(path, key=key, rows=np.array(rows), vectors=vectors.astype(np.float16))
    return dict(zip(rows, vectors))


def _looks(scan, info, folder, config, tracks, models, progress):
    """{track id: answers to the questions that tell similar people apart}."""
    path = folder / "looks.json"
    key = _hash([scan.folder.name, asdict(config.link), details.QUESTIONS, details.VIEWS])
    cached = _read_json(path)
    if cached and cached.get("key") == key:
        return {int(k): v for k, v in cached["looks"].items()}
    wanted, crops = {}, {}
    for track in tracks:
        for obs in details.choose(track, scan.size):
            wanted.setdefault(scan.samples[obs.position].frame, []).append((track.id, obs.box))
    for frame, image in videos.iter_frames(info, sorted(wanted), scan.size):
        for track_id, box in wanted[frame]:
            crops.setdefault(track_id, []).append(details.crop(image, box))
    ids, answers, step = sorted(crops), [], 64
    for start in range(0, len(ids), step):
        progress("people", 0.4 + 0.2 * start / len(ids), f"Telling people apart: {start} of {len(ids)}")
        pictures = [details.side_by_side(crops[i]) for i in ids[start:start + step]]
        answers += models.get("vlm").yes_probabilities(pictures, details.QUESTIONS)
    found = {i: [round(float(v), 4) for v in row] for i, row in zip(ids, answers)}
    _write_json(path, {"key": key, "questions": list(details.QUESTIONS), "looks": found})
    return found


def _people_stage(scan, info, folder, config, key, models, progress):
    path = folder / "people.json"
    cached = _read_json(path)
    key = f"{key}:{MEMORY_VERSION}"
    if cached and cached.get("key") == key:
        return cached["people"]
    progress("people", 0.0, "Linking people into tracks")
    vectors = _fingerprints(scan, info, folder, config, models, progress)
    tracks, glimpses = link_pieces(scan, vectors, config.link, progress)
    looks = _looks(scan, info, folder, config, tracks, models, progress)
    assign_identities(tracks, scan.size, config.identity, looks)
    glimpses = recognise_glimpses(tracks, glimpses, scan.size, config.identity)
    tracks += glimpses
    short = {t.id for t in glimpses}
    crops = folder / "people"
    if crops.is_dir():
        shutil.rmtree(crops)  # views of an earlier numbering
    crops.mkdir(exist_ok=True)
    people, wanted = [], {}
    for track in tracks:
        summary = {**summarize(track, scan.size, config.link), "looks": looks.get(track.id), "glimpse": track.id in short}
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
    _write_json(path, {"key": key, "people": people})
    return people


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


def notable_people(people, size, min_seconds=10.0):
    """Each person's stretches in view, under one label, so the notes do not greet them at every occlusion."""
    by_identity = {}
    for person in people:
        by_identity.setdefault(person["identity"], []).append(person)
    out = []
    for pieces in by_identity.values():
        labelled = [p for p in pieces if p.get("label")]
        if not labelled or sum(p["duration"] for p in pieces) < min_seconds:
            continue
        label = max(labelled, key=lambda p: p["duration"])["label"]
        out += [{**s, "label": label} for s in stretches(pieces, size, max_gap=30.0)]
    return out


def _summary_stage(folder, info, size, people, scenes, config, models, progress):
    path = folder / "summaries.json"
    cached = _read_json(path, {})
    version = f"{text.PROMPT_VERSION}:{_hash([[p['identity'], p.get('label'), p['first_seen']] for p in people])}"
    if cached.get("version") != version:
        cached = {"version": version, "minutes": {}, "video": None}
    notable = notable_people(people, size, config.summary_min_seconds)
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
