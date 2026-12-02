"""Answer a VideoMind scene question with optional on-demand SAM 3.1 tracks."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
import subprocess
import sys
from uuid import uuid4

import cv2
from PIL import Image

if __package__:
    from .describe_scene_windows import answer_question, parse_json_object
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from describe_scene_windows import answer_question, parse_json_object


MAX_OBJECTS = 2


def object_phrases(values):
    if not isinstance(values, list):
        raise ValueError("Expected a list of object phrases")
    phrases = []
    for value in values:
        if not isinstance(value, str):
            continue
        phrase = " ".join(value.casefold().split())
        if phrase and len(phrase) <= 80 and len(phrase.split()) <= 8 and phrase not in phrases:
            phrases.append(phrase)
    return phrases[:MAX_OBJECTS]


def suggest_objects(make_vlm, frames, question):
    model = make_vlm()
    try:
        raw = model.answer_video_frames(
            frames,
            "Identify up to two physical objects or people that need tracking to answer the "
            "question. Use the question to choose the target, and use the frames to name it "
            "or resolve references. Return concise detector phrases (such as child, red cup, "
            "table, or dog). Retain visually meaningful qualifiers only when supported. "
            "For a general scene question without a specific subject, return an empty list. "
            "Do not answer the question. Return only JSON: {\"objects\":[\"short noun phrase\"]}.\n"
            f"Question: {question}",
            max_new_tokens=100,
        )
    finally:
        del model
        gc.collect()
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return object_phrases(parse_json_object(raw).get("objects"))


def file_stamp(path):
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


class TrackCache:
    def __init__(self, args, video, tracker, fps):
        self.root = args.cache
        self.video = video
        self.tracker = tracker
        self.checkpoint = args.checkpoint
        self.fps = fps
        self.resolution = args.resolution
        self.threshold = args.threshold
        self.fingerprint = {
            "video": file_stamp(video),
            "checkpoint": file_stamp(self.checkpoint),
            "tracker_sha256": hashlib.sha256(tracker.read_bytes()).hexdigest(),
            "fps": fps,
            "resolution": self.resolution,
            "threshold": self.threshold,
        }

    def get(self, phrase, first, stop):
        key = {**self.fingerprint, "phrase": phrase, "first": first, "stop": stop}
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode("utf-8")).hexdigest()
        group = self.root / digest
        for manifest in sorted(group.glob("run-*/results.json")):
            try:
                return self.read(manifest, phrase, first, stop), manifest, True
            except (ValueError, TypeError, KeyError, OSError):
                continue

        attempt = group / f"run-{uuid4().hex}"
        group.mkdir(parents=True, exist_ok=True)
        log = attempt.with_suffix(".log")
        command = [
            sys.executable, "-X", "utf8", "-u", str(self.tracker), "--video", str(self.video),
            "--checkpoint", str(self.checkpoint), "--output", str(attempt),
            "--text", phrase, "--redetect-text", phrase,
            "--start", str(first / self.fps), "--seconds", str((stop - first) / self.fps),
            "--resolution", str(self.resolution), "--threshold", str(self.threshold),
        ]
        print(f"SAM 3.1: {phrase}, {first / self.fps:.2f}–{stop / self.fps:.2f}s. Log: {log}",
              file=sys.stderr, flush=True)
        with log.open("x", encoding="utf-8") as stream:
            completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        if completed.returncode:
            raise RuntimeError(f"SAM 3.1 exited with code {completed.returncode}. See {log}")
        manifest = attempt / "results.json"
        return self.read(manifest, phrase, first, stop), manifest, False

    def read(self, path, phrase, first, stop):
        result = json.loads(path.read_text(encoding="utf-8"))
        if (result["text_prompt"] != phrase or result["redetect_text"] != phrase
                or Path(result["source_video"]).resolve() != self.video
                or result["checkpoint"] != self.checkpoint.name or result["stride"] != 1
                or result["resolution"] != self.resolution
                or result["detection_threshold"] != self.threshold
                or not math.isclose(result["source_fps"], self.fps, abs_tol=0.05)):
            raise ValueError(f"Track settings do not match: {path}")
        frames = result["frames"]
        if not frames or frames[0]["frame_index"] != first or frames[-1]["frame_index"] >= stop:
            raise ValueError(f"Track range does not match: {path}")
        rows = {}
        for row in frames:
            index = row["frame_index"]
            if row["mask"] and row["bbox_xyxy"] and (path.parent / row["mask"]).is_file():
                rows[index] = row
        if len(rows) != result["frames_with_mask"]:
            raise ValueError(f"Track mask files are missing or incomplete: {path}")
        return rows


def collect_evidence(cache, phrases, frames, segment_seconds, frame_count):
    segment_size = max(1, round(segment_seconds * cache.fps))
    segments = defaultdict(list)
    for number, frame in enumerate(frames, start=1):
        index = frame["source_frame_index"]
        segments[index // segment_size * segment_size].append((number, frame))

    hints, runs = [], []
    for phrase in phrases:
        for first, selected in sorted(segments.items()):
            stop = min(first + segment_size, frame_count)
            report = {"object": phrase, "first_frame": first, "stop_frame_exclusive": stop}
            try:
                masks, manifest, hit = cache.get(phrase, first, stop)
            except (RuntimeError, OSError, ValueError, KeyError, TypeError) as exc:
                runs.append({**report, "status": "error", "message": str(exc)})
                continue
            matches = 0
            for number, frame in selected:
                row = masks.get(frame["source_frame_index"])
                if row is None:
                    continue
                x1, y1, x2, y2 = row["bbox_xyxy"]
                previous = row.get("candidate_previous_track_id")
                with Image.open(frame["image_path"]) as image:
                    width, height = image.size
                hints.append({
                    "object_hint": phrase,
                    "frame_number": number,
                    "box_xyxy_percent": [round(100 * x1 / width), round(100 * y1 / height),
                                         round(100 * x2 / width), round(100 * y2 / height)],
                    "track_id": f"{first}:T{row['track_id']}",
                    "candidate_previous_track_id": f"{first}:T{previous}" if previous is not None else None,
                })
                matches += 1
            runs.append({
                **report, "status": "tracked" if matches else "no_masks_on_answer_frames",
                "cache_hit": hit, "results_json": str(manifest),
                "frames_with_mask": len(masks), "answer_frames_with_mask": matches,
            })
    return hints, runs


class OnDemandAnswer:
    """Adapt the existing Q&A call while keeping its clean-frame citation checks."""

    def __init__(self, args, cache, make_vlm, objects, frame_count):
        self.args = args
        self.cache = cache
        self.make_vlm = make_vlm
        self.objects = objects
        self.frame_count = frame_count
        self.report = {"objects": objects, "runs": []}

    def answer_video_frames(self, frames, prompt, max_new_tokens):
        if not self.objects and not self.args.object:
            try:
                self.objects = suggest_objects(self.make_vlm, frames, self.args.question)
            except (ValueError, TypeError) as exc:
                self.report["object_selection_error"] = str(exc)
        self.report["objects"] = self.objects
        hints, runs = collect_evidence(
            self.cache, self.objects, frames, self.args.segment_seconds, self.frame_count,
        )
        self.report.update(runs=runs, hints_used=len(hints))
        if hints:
            prompt += (
                "\nSAM 3.1 attention hints follow. Box coordinates are percentages of the clean image "
                "width/height (left, top, right, bottom). Inspect the pixels to confirm the object "
                "and action. Missing masks do not establish absence. Track IDs are local to one "
                "object and time segment, and links across a gap are tentative. Cite only the "
                "numbered clean images. Hints: " + json.dumps(hints, ensure_ascii=False)
            )
        return self.make_vlm().answer_video_frames(frames, prompt, max_new_tokens=max_new_tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/sam3.1_multiplex.pt"))
    parser.add_argument("--object", action="append", default=[],
                        help="Override automatic object selection. Repeat for a second object.")
    parser.add_argument("--video", type=Path, help="Path to the original video if it was moved.")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--mode", choices=("clean", "tracked"), default="clean",
                        help="Scene index variant used to find the answer frames.")
    parser.add_argument("--resolution", type=int, default=1008)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--segment-seconds", type=float, default=8)
    parser.add_argument("--model")
    args = parser.parse_args()
    if not args.question.strip():
        parser.error("--question cannot be empty")
    objects = object_phrases(args.object)
    if args.object and not objects:
        parser.error("--object needs a short noun phrase")
    if len(args.object) > MAX_OBJECTS:
        parser.error("Supply up to two --object flags")
    if (not math.isfinite(args.segment_seconds) or args.segment_seconds <= 0
            or args.resolution <= 0 or not 0 <= args.threshold <= 1):
        parser.error("Use positive segment length and resolution and a threshold between 0 and 1")

    args.index = args.index.resolve()
    args.checkpoint = args.checkpoint.resolve()
    args.cache = (args.cache or args.index.parent / "sam31_cache").resolve()
    tracker = Path(__file__).resolve().with_name("track_scene_sam31.py")
    try:
        index = json.loads(args.index.read_text(encoding="utf-8"))
        video = (args.video or Path(index["source_video"])).resolve()
        if not video.is_file():
            raise ValueError("The source video is missing. Use --video with its current path.")
        if PureWindowsPath(index["source_video"]).name.casefold() != video.name.casefold():
            raise ValueError("--video must be the same source used to build the scene index.")
        for path in (args.checkpoint, tracker):
            if not path.is_file():
                raise ValueError(f"Missing file: {path}")
        capture = cv2.VideoCapture(str(video))
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            if not capture.isOpened() or not all(math.isfinite(value) and value > 0 for value in (fps, count)):
                raise ValueError(f"Could not read frame count and FPS from {video}")
        finally:
            capture.release()
        frame_count = round(count)
        if any(not 0 <= row["source_frame_index"] < frame_count for row in index["frames"]):
            raise ValueError("The scene index contains frame numbers outside this video.")
        model_name = args.model or index.get("model") or "Qwen/Qwen2.5-VL-3B-Instruct"

        from src.reasoning.vlm import VisionLanguageModel

        def make_vlm():
            return VisionLanguageModel(model_name=model_name)

        cache = TrackCache(args, video, tracker, fps)
        vlm = OnDemandAnswer(args, cache, make_vlm, objects, frame_count)
        answer = answer_question(vlm, args.index, args.question, args.mode)
        answer["segmentation"] = vlm.report
        print(json.dumps(answer, indent=2, ensure_ascii=False))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"Object query failed: {exc}\n")


if __name__ == "__main__":
    main()
