"""Run the whole object-history pipeline for one question."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter
import uuid

from src.object_history import handoff as hf
from src.object_history import video as videos
from src.object_history.appearance import descriptor_similarity
from src.object_history.geometry import box_iou, format_time, scale_box
from src.object_history.report import (
    compose_answer, identity_verdict, instance_fit, question_intent, question_time, rank_stays, stay_score,
    stay_summary, unattended_periods,
)
from src.object_history.scan import ScanConfig, load_scan, run_scan
from src.object_history.stays import StayConfig, find_stays, manual_stay

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = ROOT / "outputs" / "object_history"
PERSON_PROMPT = (
    "Describe this person's visible clothing and appearance in one short phrase of at most "
    "12 words, for example 'man in a grey hoodie and jeans'. Describe only what is visible."
)


@dataclass
class HistoryRequest:
    video: Path
    object_phrase: str
    question: str = ""
    instance: int | None = None            # a stay id from a previous answer
    selection: tuple | None = None         # (seconds, x1, y1, x2, y2) normalised box on the video
    cache_dir: Path = DEFAULT_CACHE
    sample_seconds: float = 1.0
    resolution: int = 1008
    max_instances: int = 2
    describe_people: bool = True
    scan: ScanConfig | None = None
    stays: StayConfig = field(default_factory=StayConfig)
    handoff: hf.HandoffConfig = field(default_factory=hf.HandoffConfig)


def slug(text, limit=40):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:limit] or "x"


def _hash(value):
    return hashlib.sha1(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:8]


def scan_folder(request, info):
    config = request.scan or ScanConfig(object_phrase=request.object_phrase, sample_seconds=request.sample_seconds,
                                        resolution=request.resolution)
    folder = (Path(request.cache_dir) / f"{slug(info.path.stem)}-{videos.fingerprint(info.path)[:10]}"
              / f"{slug(config.object_phrase)}-{_hash(config.key())}")
    return folder, config


class _Lazy:
    """Create an expensive model the first time it is needed and keep it."""

    def __init__(self, factory):
        self.factory, self.value = factory, None

    def __call__(self):
        if self.value is None:
            self.value = self.factory()
        return self.value


def run_history(request, progress=None, segmenter=None, describer=None):
    """Answer an object-history question. Returns the answer dictionary.

    ``segmenter`` is an object with the Sam31Segmenter interface, or a factory for one.
    ``describer`` is a callable (image path) -> short description, or None.
    """
    timings, started = {}, perf_counter()
    progress = progress or (lambda *args: None)
    if segmenter is None:
        from src.object_history.segmenter import Sam31Segmenter

        segmenter = _Lazy(lambda: Sam31Segmenter(resolution=request.resolution))
    elif not callable(getattr(segmenter, "encode", None)):
        segmenter = _Lazy(segmenter)
    else:
        model = segmenter
        segmenter = lambda: model  # noqa: E731

    info = videos.probe(request.video)
    folder, scan_config = scan_folder(request, info)
    progress("scan", 0.0, "Scanning the video for the object and for people")
    scan = run_scan(info.path, folder, scan_config, segmenter, progress)
    timings["scan"] = round(perf_counter() - started, 1)

    progress("stays", 0.0, "Finding where the object rests")
    mark = perf_counter()
    stays = _cached_stays(scan, request.stays, progress)
    timings["stays"] = round(perf_counter() - mark, 1)

    intent = question_intent(request.question)
    at_time = question_time(request.question)
    selected = None
    if request.selection is not None:
        seconds, x1, y1, x2, y2 = request.selection
        width, height = scan.size
        box = (x1 * width, y1 * height, x2 * width, y2 * height)
        selected = next((s for s in stays if box_iou(s.anchor, box) >= 0.3
                         and scan.samples[s.first].t - 1 <= seconds <= scan.samples[s.last].t + 1), None)
        if selected is None:
            selected = manual_stay(scan, seconds, box, request.stays)
            selected.id = max((s.id for s in stays), default=0) + 1
            stays.append(selected)
    elif request.instance is not None:
        selected = next((s for s in stays if s.id == request.instance), None)
        if selected is None:
            raise ValueError(f"Object #{request.instance} is not among the {len(stays)} found.")

    run_dir = folder / "runs" / uuid.uuid4().hex[:12]
    run_dir.mkdir(parents=True)
    base = {
        "run_id": run_dir.name, "question": request.question, "object_phrase": request.object_phrase,
        "video": str(info.path), "duration": round(info.duration, 2), "intent": intent, "question_time": at_time,
        "coverage": {"samples": len(scan.samples), "sample_seconds": scan.interval,
                     "resting_objects_found": len(stays)},
    }
    if not stays:
        result = {**base, "status": "not_found", "instances": [], "events": [], "people": {},
                  "answer": (f"I did not find a {request.object_phrase} resting anywhere in the video. "
                             "Try a different object name, or select the object on a paused frame.")}
        return _finish(result, run_dir, timings, started)

    candidates = [selected] if selected is not None else rank_stays(scan, stays, intent, at_time)[: request.max_instances]
    instances = []
    for number, stay in enumerate(candidates):
        progress("handoff", number / len(candidates), f"Inspecting how object #{stay.id} arrived and left")
        mark = perf_counter()
        instances.append(_instance(scan, stay, info, segmenter, request, run_dir, progress))
        timings[f"instance_{stay.id}"] = round(perf_counter() - mark, 1)

    if describer is not None and request.describe_people:
        progress("describe", 0.0, "Describing the people involved")
        for instance in instances:
            for event in ("placement", "removal"):
                person = (instance.get(event) or {}).get("person")
                if person and person.get("crop") and not person.get("description"):
                    try:
                        person["description"] = _clean_description(describer(run_dir / person["crop"]))
                    except Exception as exc:  # the answer stands without a description
                        person["description_error"] = str(exc)

    prior = {s.id: stay_score(scan, s, intent, at_time) for s in candidates}
    primary = _choose(instances, intent, prior)
    others = [stay_summary(scan, s) for s in rank_stays(scan, stays, intent, at_time) if s.id != primary["id"]]
    answer = compose_answer(primary, intent, request.object_phrase, others if selected is None else ())
    result = {
        **base, "status": "answered", "answer": answer, "instance": primary,
        "instances": instances, "other_instances": others[:20],
        "events": _events(primary), "people": _people(instances),
        "limitations": [
            "The video is sampled about once per second; brief events between samples are inferred from "
            "the surrounding samples and re-examined at several frames per second near each change.",
            "Person identity is compared by clothing colour, which can confuse people dressed alike.",
            "The method assumes a fixed camera. A moving camera breaks the location-based checks.",
        ],
    }
    return _finish(result, run_dir, timings, started)


def _finish(result, run_dir, timings, started):
    timings["total"] = round(perf_counter() - started, 1)
    result["timings"] = timings
    result["run_dir"] = str(run_dir)
    (run_dir / "answer.json").write_text(json.dumps(result, indent=2, default=_json_default), encoding="utf-8")
    return result


def _json_default(value):
    import numpy as np

    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def _cached_stays(scan, config, progress):
    from src.object_history.stays import Stay

    path = scan.folder / f"stays-{_hash(asdict(config))}.json"
    if path.is_file():
        rows = json.loads(path.read_text(encoding="utf-8"))
        return [Stay(r["id"], tuple(r["anchor"]), [tuple(h) for h in r["hits"]],
                     {int(k): v for k, v in r["states"].items()}, r["first"], r["last"], r["before"], r["after"],
                     {int(k): v for k, v in r["attended"].items()}, r["site"]) for r in rows]
    stays = find_stays(scan, config, progress=progress)
    rows = [{"id": s.id, "anchor": list(s.anchor), "hits": [[p, sc, list(b)] for p, sc, b in s.hits],
             "states": s.states, "first": s.first, "last": s.last, "before": s.before, "after": s.after,
             "attended": s.attended, "site": s.site} for s in stays]
    path.write_text(json.dumps(rows), encoding="utf-8")
    return stays


def _clean_description(text):
    text = " ".join(str(text).split()).strip(" .\"'")
    return text[:120]


def _place_text(anchor, size):
    width, height = size
    cx, cy = (anchor[0] + anchor[2]) / 2 / width, (anchor[1] + anchor[3]) / 2 / height
    horizontal = "left" if cx < 0.36 else "right" if cx > 0.64 else "centre"
    vertical = "top" if cy < 0.36 else "bottom" if cy > 0.64 else "middle"
    where = "centre of the view" if (horizontal, vertical) == ("centre", "middle") else f"{vertical} {horizontal} of the view"
    return f"resting in the {where}"


def _instance(scan, stay, info, segmenter, request, run_dir, progress):
    summary = stay_summary(scan, stay)
    instance = {
        "id": stay.id, "summary": summary, "place_text": _place_text(stay.anchor, scan.size),
        "unattended": unattended_periods(scan, stay), "placement": None, "removal": None,
        "thumbnail": _object_thumbnail(scan, stay, info, run_dir),
    }
    model = segmenter()
    labels = iter("ABCDEFGH")
    if stay.before is not None:
        instance["placement"] = _boundary(scan, stay, hf.PLACEMENT, info, model, request, run_dir, labels)
    if stay.after is not None:
        instance["removal"] = _boundary(scan, stay, hf.REMOVAL, info, model, request, run_dir, labels)
    placer = (instance["placement"] or {}).get("person")
    taker = (instance["removal"] or {}).get("person")
    if placer and taker:
        similarity = descriptor_similarity(placer.pop("_descriptor", None), taker.pop("_descriptor", None))
        instance["identity"] = {"similarity": None if similarity is None else round(similarity, 3),
                                "verdict": identity_verdict(similarity)}
        if instance["identity"]["verdict"] == "likely_same":
            taker["label"] = f"{taker['label']} (probably {placer['label']} again)"
    for event in (instance["placement"], instance["removal"]):
        if event and event.get("person"):
            event["person"].pop("_descriptor", None)
    return instance


def _object_thumbnail(scan, stay, info, run_dir):
    position, _, box = max(stay.hits, key=lambda hit: hit[1])
    sample = scan.samples[position]
    frame = videos.read_frames(info, [sample.frame], scan.size).get(sample.frame)
    if frame is None:
        return None
    name = f"object_{stay.id}.jpg"
    hf.save(run_dir / name, hf.crop(frame, box, pad=0.6, min_side=160))
    full = f"object_{stay.id}_scene.jpg"
    hf.save(run_dir / full, hf.draw(frame, sample.t, anchor=stay.anchor, object_box=box, label=f"object #{stay.id}"))
    return {"crop": name, "scene": full, "t": round(sample.t, 2)}


def _boundary(scan, stay, kind, info, model, request, run_dir, labels):
    analysis = hf.analyze_boundary(scan, stay, kind, model, info, request.handoff)
    frames = analysis.get("_frames", [])
    event = {key: value for key, value in analysis.items() if not key.startswith("_")}
    interval = stay_summary(scan, stay)["arrival" if kind == hf.PLACEMENT else "departure"]
    event["interval"] = interval
    event["evidence"] = []
    if not frames:
        return event
    handler = None
    if analysis.get("status") == "handler_found":
        profile = hf.handler_profile(analysis)
        handler = analysis["handler_track"]
        label = f"Person {next(labels)}"
        person = {"label": label, "track": handler, "_descriptor": profile["descriptor"]}
        if profile["best"] is not None:
            position, detection = profile["best"]
            name = f"person_{stay.id}_{kind}.jpg"
            hf.save(run_dir / name, hf.crop(frames[position].image, detection.box, pad=0.08, min_side=200))
            person["crop"] = name
            person["crop_t"] = round(frames[position].t, 2)
            person["box"] = [round(v, 1) for v in detection.box]
        event["person"] = person
        # Follow the handler away from the object (and, for a placement, back to where they came from).
        follow_cfg = request.handoff
        if kind == hf.REMOVAL and profile["last"] is not None:
            position, detection = profile["last"]
            start = frames[position]
            extra = [frames[position].object_box] if frames[position].object_box is not None else []
            event["follow"] = _strip(hf.follow_person(model, info, scan.size, scan.grid, start, detection.box, +1,
                                                      follow_cfg, extra_boxes=extra))
        if kind == hf.PLACEMENT and profile["last"] is not None:
            position, detection = profile["last"]
            event["follow_after"] = _strip(hf.follow_person(model, info, scan.size, scan.grid, frames[position],
                                                            detection.box, +1, follow_cfg))
    for number, (caption, position) in enumerate(hf.evidence_frames(analysis, stay.anchor)):
        frame = frames[position]
        handler_box = next((p.box for p, t in zip(frame.people, frame.person_track) if t == handler), None)
        name = f"{kind}_{stay.id}_{number}.jpg"
        hf.save(run_dir / name, hf.draw(frame.image, frame.t, anchor=stay.anchor, object_box=frame.object_box,
                                        handler_box=handler_box, label=caption))
        event["evidence"].append({"t": round(frame.t, 2), "image": name, "caption": caption})
    if kind == hf.REMOVAL and event.get("follow") and event["follow"].get("ending", "").startswith("left_view"):
        event["evidence"].append(_follow_evidence(event["follow"], info, scan, run_dir, stay, "leaves the view"))
    event["evidence"] = [e for e in event["evidence"] if e]
    return event


def _follow_evidence(follow, info, scan, run_dir, stay, caption):
    rows = [s for s in follow["steps"] if s["box"] is not None]
    if not rows:
        return None
    row = rows[-1]
    frame = videos.read_frames(info, [row["frame"]], scan.size).get(row["frame"])
    if frame is None:
        return None
    name = f"exit_{stay.id}.jpg"
    hf.save(run_dir / name, hf.draw(frame, row["t"], handler_box=row["box"], object_box=row.get("object_box"),
                                    label=caption))
    return {"t": row["t"], "image": name, "caption": caption}


def _strip(follow):
    follow = dict(follow)
    follow.pop("descriptor", None)
    follow["steps"] = [{**s, "box": None if s["box"] is None else [round(v, 1) for v in s["box"]],
                        **({"object_box": None if s.get("object_box") is None else [round(v, 1) for v in s["object_box"]]}
                           if "object_box" in s else {})}
                       for s in follow["steps"]]
    follow["last_box"] = [round(v, 1) for v in follow["last_box"]] if follow.get("last_box") else None
    return follow


def _choose(instances, intent, prior):
    """The instance that best answers the question: the scan-based ranking score plus a small
    bonus when the dense analysis found what the question asks about (e.g. a taker)."""
    if not instances:
        return None
    return max(reversed(instances), key=lambda i: prior.get(i["id"], 0.0) + instance_fit(i, intent))


def _events(instance):
    events = []
    summary = instance["summary"]
    if summary["arrival"] is None:
        events.append({"kind": "present_at_start", "start": summary["first_seen"], "end": summary["first_seen"],
                       "text": "Already in place when the video starts",
                       "evidence": [_thumb_evidence(instance)] if instance.get("thumbnail") else []})
    elif instance.get("placement"):
        p = instance["placement"]
        who = p.get("person", {}).get("label", "Unknown person")
        events.append({"kind": "placed", "start": summary["arrival"][0], "end": summary["arrival"][1],
                       "text": f"{who} puts it down", "evidence": p.get("evidence", [])})
    for start, end in instance.get("unattended", []):
        events.append({"kind": "unattended", "start": start, "end": end,
                       "text": f"Nobody next to it for {format_time(end - start)}", "evidence": []})
    if summary["departure"] is None:
        events.append({"kind": "present_at_end", "start": summary["last_seen"], "end": summary["last_seen"],
                       "text": "Still in place at the end of the video", "evidence": []})
    elif instance.get("removal"):
        r = instance["removal"]
        who = r.get("person", {}).get("label", "Unknown person")
        events.append({"kind": "taken", "start": summary["departure"][0], "end": summary["departure"][1],
                       "text": f"{who} takes it" + (" and carries it away" if r.get("carried") else ""),
                       "evidence": r.get("evidence", [])})
        follow = r.get("follow") or {}
        if follow.get("ending", "").startswith("left_view"):
            events.append({"kind": "exit", "start": follow["last_seen_t"], "end": follow["last_seen_t"],
                           "text": f"{who} leaves the view ({follow['ending'].rsplit('_', 1)[1]} side)",
                           "evidence": []})
    return sorted(events, key=lambda e: e["start"])


def _thumb_evidence(instance):
    thumb = instance["thumbnail"]
    return {"t": thumb["t"], "image": thumb["scene"], "caption": f"object #{instance['id']}"}


def _people(instances):
    people = {}
    for instance in instances:
        for kind in ("placement", "removal"):
            person = (instance.get(kind) or {}).get("person")
            if person:
                people[f"{instance['id']}:{kind}"] = {k: v for k, v in person.items() if not k.startswith("_")}
    return people


def describe_with_vlm(vlm):
    """Adapt VisionLanguageModel.answer_image to the describer interface."""
    return lambda path: vlm.answer_image(path, PERSON_PROMPT, max_new_tokens=32)


def scaled(box, factor):
    return scale_box(box, factor)
