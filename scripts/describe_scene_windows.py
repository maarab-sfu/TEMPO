"""Index timestamped scene observations and answer questions from clean frames."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path, PureWindowsPath
import re
import sys

import cv2


def load_hints(sources, video, fps):
    hints = defaultdict(list)
    for number, (label, filename) in enumerate(sources, start=1):
        path = Path(filename)
        manifest = json.loads(path.read_text(encoding="utf-8-sig"))
        source = manifest.get("source_video")
        if not isinstance(source, str) or PureWindowsPath(source).name.casefold() != video.name.casefold():
            raise ValueError(f"Track source filename does not match {video.name}: {path}")
        if not math.isclose(float(manifest["source_fps"]), fps, abs_tol=0.05):
            raise ValueError(f"Track and video FPS disagree: {path}")
        for row in manifest["frames"]:
            frame_id = row["frame_index"]
            track_id = row.get("track_id")
            if type(frame_id) is not int or frame_id < 0 or track_id is None or not row.get("mask"):
                continue
            previous = row.get("candidate_previous_track_id")
            overlay = path.parent / row["overlay"] if row.get("overlay") else None
            hints[frame_id].append({
                "object_hint": label,
                "track_id": f"S{number}:T{track_id}",
                "candidate_previous_track_id": f"S{number}:T{previous}" if previous is not None else None,
                "bbox_xyxy": row.get("bbox_xyxy"),
                "overlay_path": str(overlay.resolve()) if overlay and overlay.is_file() else None,
            })
    return hints


def extract_frames(capture, output, fps, args):
    first = round(args.start * fps)
    stop = None if args.seconds is None else first + max(1, round(args.seconds * fps))
    if first and not capture.set(cv2.CAP_PROP_POS_FRAMES, first):
        raise ValueError(f"Could not seek to source frame {first}")
    folder = output / "frames"
    folder.mkdir()
    samples = []
    index, next_sample = first, first
    step = fps / min(fps, args.sample_fps)
    while stop is None or index < stop:
        ok, image = capture.read()
        if not ok:
            break
        if index == next_sample:
            image_path = f"frames/{index:08d}.jpg"
            ok, data = cv2.imencode(".jpg", image)
            if not ok:
                raise OSError(f"Could not encode {image_path}")
            data.tofile(output / image_path)
            timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not math.isfinite(timestamp) or timestamp < 0 or (index and timestamp <= 0) or (
                samples and timestamp <= samples[-1]["timestamp"]
            ):
                timestamp = index / fps
                if samples:
                    previous = samples[-1]
                    timestamp = max(timestamp, previous["timestamp"]
                                    + (index - previous["source_frame_index"]) / fps)
            samples.append({
                "source_frame_index": index,
                "timestamp": round(timestamp, 6),
                "image_path": image_path,
            })
            next_sample = first + round(len(samples) * step)
        index += 1
    if not samples:
        raise ValueError("No frames decoded in the selected video range")
    return samples


def make_windows(samples, size):
    # Use half-window overlap and align the last full window to the end.
    last_start = max(0, len(samples) - size)
    starts = list(range(0, last_start + 1, max(1, size // 2)))
    if starts[-1] != last_start:
        starts.append(last_start)
    return [samples[start:start + size] for start in starts]


def model_frames(window, root, hints):
    frames = []
    # At most two overlay images per window, spaced across the available hints.
    choices = [(row["source_frame_index"], hint) for row in window
               for hint in hints.get(row["source_frame_index"], []) if hint["overlay_path"]]
    overlays = defaultdict(list)
    if choices:
        overlays[choices[0][0]].append(choices[0][1])
        if len(choices) > 1:
            overlays[choices[-1][0]].append(choices[-1][1])
    # Preserve clean-image ordering, including when a hint shares its timestamp.
    for row in window:
        frames.append({**row, "image_path": str(root / row["image_path"]), "is_clean": True})
        for hint in overlays[row["source_frame_index"]]:
            frames.append({**row, "image_path": hint["overlay_path"], "is_clean": False,
                           "track_id": hint["track_id"]})
    return frames


def frame_legend(frames):
    return "\n".join(
        f"Frame {number}: source frame {row['source_frame_index']} at {row['timestamp']:.3f}s, "
        + ("clean image" if row["is_clean"] else f"tracker overlay ({row['track_id']})")
        for number, row in enumerate(frames, start=1)
    )


OBSERVATION_PROMPT = """Describe the scene in the ordered clean images. Include people, objects,
actions and changes that are visually important. Use specific object names where the images
support them, and describe surrounding objects even when there is no tracker output.
Cite only numbered clean images from the legend. Distinguish a visible change from its
possible cause. Two or more distinct clean frames are required to report a change.
Treat exits, occlusion, and whether an object is the same after a gap as uncertain if the
images do not establish them. State what remains uncertain, without inventing explanations.
Return only JSON, with at most six observations, in this format:
{"observations":[{"claim":"short sentence","objects":["specific noun phrase"],"kind":"visible",
"frames":[1]}],"uncertainties":["short sentence"]}
Use kind "visible" for a single-frame observation, "change" for a directly visible
change across frames, or "inference" for a qualified interpretation supported by frames.
"""


def parse_json(raw):
    candidate = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", candidate, flags=re.DOTALL | re.IGNORECASE)
    return json.loads(fenced[1] if fenced else candidate)


def parse_json_object(raw):
    value = parse_json(raw)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def citations(number_list, frames, minimum=1):
    if not isinstance(number_list, list):
        return []
    clean = {}
    for number in number_list:
        if type(number) is not int or not 1 <= number <= len(frames) or not frames[number - 1]["is_clean"]:
            return []
        row = frames[number - 1]
        clean[row["source_frame_index"]] = {
            "source_frame_index": row["source_frame_index"], "timestamp": row["timestamp"]
        }
    return [clean[i] for i in sorted(clean)] if len(clean) >= minimum else []


def observe(vlm, window, root, hints):
    frames = model_frames(window, root, hints)
    prompt = OBSERVATION_PROMPT + "\nImage legend:\n" + frame_legend(frames)
    metadata = [
        {"source_frame": row["source_frame_index"],
         **{key: value for key, value in hint.items() if key != "overlay_path"}}
        for row in window for hint in hints.get(row["source_frame_index"], [])
    ]
    if metadata:
        prompt += (
            "\nOptional tracker hints follow. Verify the object and its motion in the clean images. "
            "A missing observation does not establish absence. Track IDs can be wrong and links "
            "to previous IDs are tentative. Overlays are attention cues only. Hints: "
            + json.dumps(metadata, ensure_ascii=False)
        )
    raw = vlm.answer_video_frames(frames, prompt, max_new_tokens=640)
    return parse_observations(raw, frames)


def observation_rows(value):
    """Accept plain rows, nested observations and lists of response objects."""
    items = value if isinstance(value, list) else [value]
    rows, uncertainties = [], []
    for item in items:
        if not isinstance(item, dict):
            rows.append(item)
            continue
        for key in ("uncertainty", "uncertainties"):
            notes = item.get(key)
            if isinstance(notes, str):
                uncertainties.append(notes)
            elif isinstance(notes, list):
                uncertainties.extend(note for note in notes if isinstance(note, str))
        if isinstance(item.get("observations"), list):
            rows.extend(item["observations"])
        else:
            rows.append(item.get("observation", item))
    return rows, list(dict.fromkeys(uncertainties))


def parse_observations(raw, frames):
    try:
        value = parse_json(raw)
        if not isinstance(value, (dict, list)):
            raise ValueError("Expected observations")
        items, uncertainties = observation_rows(value)
    except (TypeError, ValueError):
        return {"status": "parse_error", "observations": [], "raw_output": raw}

    observations, rejected = [], 0
    for item in items:
        if not isinstance(item, dict):
            rejected += 1
            continue
        claim, kind, labels = item.get("claim"), item.get("kind"), item.get("objects")
        if kind == "new":
            kind = "visible"
        evidence = citations(item.get("frames"), frames, 2 if kind == "change" else 1)
        if (not isinstance(claim, str) or not claim.strip() or kind not in ("visible", "change", "inference")
                or not isinstance(labels, list) or not all(isinstance(label, str) for label in labels)
                or not evidence):
            rejected += 1
            continue
        observations.append({"claim": claim.strip(), "kind": kind, "objects": labels, "evidence": evidence})
    result = {"status": "parsed", "observations": observations, "rejected_observations": rejected,
              "uncertainties": uncertainties}
    if rejected:
        result["raw_output"] = raw
    return result


def recover_clean_observations(index):
    """Recover earlier clean-mode responses using their original image order."""
    frames = {row["source_frame_index"]: {**row, "is_clean": True} for row in index["frames"]}
    recovered = 0
    for window in index["windows"]:
        clean = window["results"].get("clean", {})
        raw = clean.get("raw_output")
        if clean.get("status") == "parse_error" and isinstance(raw, str):
            result = parse_observations(raw, [frames[i] for i in window["frame_indices"]])
            if result["observations"]:
                window["results"]["clean"] = result
                recovered += len(result["observations"])
    return recovered


def build_index(args, vlm):
    video, output = args.video.resolve(), args.output.resolve()
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {video}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video decoder did not report a usable frame rate")
        hints = load_hints(args.track, video, fps)
        output.mkdir(parents=True)
        samples = extract_frames(capture, output, fps, args)
    finally:
        capture.release()

    modes = ("clean", "tracked") if args.mode == "both" else (args.mode,)
    index = {"schema_version": 1, "source_video": str(video), "model": args.model,
             "frames": samples, "windows": []}
    size = max(1, round(args.window_seconds * min(fps, args.sample_fps)))
    matched = sum(frame["source_frame_index"] in hints for frame in samples)
    if "tracked" in modes:
        print(f"{matched}/{len(samples)} sampled frames have a matching tracker observation.", flush=True)
    with (output / "windows.jsonl").open("x", encoding="utf-8") as progress:
        for number, window in enumerate(make_windows(samples, size), start=1):
            print(f"Window {number}: {window[0]['timestamp']:.2f}–{window[-1]['timestamp']:.2f}s", flush=True)
            row = {"window_id": number, "frame_indices": [f["source_frame_index"] for f in window],
                   "results": {mode: observe(vlm, window, output, hints if mode == "tracked" else {})
                               for mode in modes}}
            progress.write(json.dumps(row, ensure_ascii=False) + "\n")
            progress.flush()
            index["windows"].append(row)
    index["track_hint_frame_count"] = matched
    path = output / "scene_observations.json"
    path.write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def tokens(text):
    stop = {"a", "an", "and", "are", "at", "did", "does", "happen", "in", "is", "of", "on",
            "the", "there", "to", "was", "what", "when", "where", "which", "who", "with",
            "do", "doing", "around", "about", "near", "s", "sec", "secs", "second", "seconds"}
    aliases = (
        ("child", "children", "kid", "kids", "boy", "boys", "girl", "girls"),
        ("sofa", "couch"), ("bicycle", "bike"), ("motorcycle", "motorbike"),
        ("cellphone", "smartphone", "phone"), ("television", "tv"),
    )
    words = set(re.findall(r"\w+", re.sub(r"['’]s\b", "", text.casefold()))) - stop
    # Expand retrieval vocabulary without declaring two visible instances identical.
    for group in aliases:
        if words.intersection(group):
            words.add(group[0])
    return words


def question_time(question):
    match = re.search(
        r"\b(?:at|around|about|near)\s+(?:(\d+):([0-5]\d)(?![\d:])|(\d+(?:\.\d+)?)\s*"
        r"(?:seconds?|secs?|s)\b)",
        question, flags=re.IGNORECASE,
    )
    if not match:
        return None
    minutes, seconds, decimal = match.groups()
    return float(decimal) if decimal is not None else 60 * int(minutes) + int(seconds)


def select_window_frames(indices, relevant, timestamps, target_time):
    """Fit evidence for whole claims into the three-image window budget."""
    selected, context = set(), []
    for _, item in relevant[:2]:
        cited = sorted({entry["source_frame_index"] for entry in item["evidence"]})
        if not cited or any(index not in indices for index in cited):
            continue
        endpoints = {cited[0], cited[-1]}
        if len(selected | endpoints) <= 3:
            selected.update(endpoints)
            context.append((item, sorted(endpoints)))

    if target_time is not None:
        nearby = sorted(indices, key=lambda index: abs(timestamps[index] - target_time))
    elif selected:
        low, high = min(selected), max(selected)
        nearby = sorted(indices, key=lambda index: (
            index < low or index > high, abs(index - (low + high) / 2)
        ))
    else:
        nearby = [indices[0], indices[len(indices) // 2], indices[-1]]
    for index in nearby:
        if len(selected) == 3:
            break
        selected.add(index)
    return selected, context


def answer_question(vlm, index_path, question, mode):
    index = json.loads(index_path.read_text(encoding="utf-8"))
    windows = index["windows"]
    if not windows:
        raise ValueError("The scene index has no windows")
    available = {key for row in windows for key in row["results"]}
    mode = mode or ("tracked" if "tracked" in available else "clean")
    if mode not in available:
        raise ValueError(f"No {mode} observations in this index")
    recovered = recover_clean_observations(index) if mode == "clean" else 0
    timestamps = {row["source_frame_index"]: row["timestamp"] for row in index["frames"]}
    target_time = question_time(question)
    if target_time is not None:
        # Search windows that cover the requested time. For a point between samples,
        # use the closest window(s) if no window spans it.
        def window_distance(row):
            start, end = (timestamps[i] for i in (row["frame_indices"][0], row["frame_indices"][-1]))
            return max(start - target_time, target_time - end, 0)

        if target_time < min(timestamps.values()) - 0.5 or target_time > max(timestamps.values()) + 0.5:
            return {"question": question, "mode": mode, "status": "insufficient",
                    "answer": "The requested time is outside the indexed frames.", "evidence": [],
                    "retrieval": {"used_fallback": False, "window_ids": [],
                                  "recovered_observations": recovered, "target_time": target_time,
                                  "selected_frame_indices": []}}
        closest = min(map(window_distance, windows))
        windows = [row for row in windows if window_distance(row) == closest]
    terms = tokens(question)
    activity_question = bool(re.search(r"\bdoing\b|\bwhat\s+(?:does|did)\b.*\bdo\b",
                                       question, flags=re.IGNORECASE))
    ranked = []
    for row in windows:
        observations = row["results"].get(mode, {}).get("observations", [])
        relevant = []
        for item in observations:
            words = tokens(" ".join([item["claim"], *item["objects"]]))
            score = len(terms & words)
            if score:
                # For a broad activity question, prefer a concrete action over a generic change.
                vague = re.search(r"\b(?:has |have )?changed\b|position relative to",
                                  item["claim"], flags=re.IGNORECASE)
                activity_hint = activity_question and item["kind"] != "inference" and not vague
                relevant.append((2 * score + int(activity_hint), item))
        relevant.sort(key=lambda item: -item[0])
        ranked.append((row, relevant))
    ranked.sort(key=lambda item: -max((score for score, _ in item[1]), default=0))
    fallback = not ranked[0][1]
    if fallback and len(ranked) > 3:
        ranked = [ranked[0], ranked[len(ranked) // 2], ranked[-1]]
    else:
        diverse, covered = [], set()
        for entry in ranked:
            indices = set(entry[0]["frame_indices"])
            if len(indices - covered) >= max(1, len(indices) // 2):
                diverse.append(entry)
                covered.update(indices)
        ranked = diverse

    selected, context = set(), []
    selected_windows = ranked[:3]
    for row, relevant in selected_windows:
        indices, supported = select_window_frames(row["frame_indices"], relevant, timestamps, target_time)
        selected.update(indices)
        context.extend(supported)
    frames = [
        {**row, "image_path": str(index_path.parent / row["image_path"]), "is_clean": True}
        for row in index["frames"] if row["source_frame_index"] in selected
    ]
    numbers = {frame["source_frame_index"]: number for number, frame in enumerate(frames, start=1)}
    context = [
        {"kind": item["kind"], "claim": item["claim"], "frames": [numbers[index] for index in endpoints]}
        for item, endpoints in context
    ]
    prompt = (
        "Answer the user's question from the supplied clean images. Retrieved descriptions are search "
        "hints. Check the images yourself. Where visible, name the specific action and the object "
        "involved. If the evidence cannot answer the question, say so. "
        "Return only JSON with keys answer and frames. The frames list must contain only numbered "
        "clean images that directly support the answer, or [] if evidence is insufficient. "
        "Prefer the smallest set of decisive frames. Cite before and after frames for changes.\n"
        f"Question: {question}\nImage legend:\n{frame_legend(frames)}\n"
        f"Retrieved descriptions: {json.dumps(context, ensure_ascii=False)}"
    )
    raw = vlm.answer_video_frames(frames, prompt, max_new_tokens=300)
    retrieval = {
        "used_fallback": fallback,
        "window_ids": [row["window_id"] for row, _ in selected_windows],
        "recovered_observations": recovered,
        "target_time": target_time,
        "selected_frame_indices": [frame["source_frame_index"] for frame in frames],
    }
    try:
        result = parse_json_object(raw)
        answer = result.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Missing answer")
        evidence = citations(result.get("frames"), frames)
    except (TypeError, ValueError):
        return {"question": question, "mode": mode, "status": "parse_error",
                "answer": "The model did not return a usable answer.", "evidence": [],
                "retrieval": retrieval}
    return {"question": question, "mode": mode, "status": "cited" if evidence else "insufficient",
            "answer": answer if evidence else "The selected frames did not establish an answer.",
            "evidence": evidence, "retrieval": retrieval}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--index", type=Path, help="Ask a question using a saved scene_observations.json.")
    parser.add_argument("--output", type=Path, help="New directory for scene indexing.")
    parser.add_argument("--track", action="append", nargs=2, default=[], metavar=("OBJECT", "RESULTS_JSON"),
                        help="Optional named tracker results. Repeat for more objects.")
    parser.add_argument("--mode", choices=["clean", "tracked", "both"])
    parser.add_argument("--question", help="An optional question about any visible object or event.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--sample-fps", type=float, default=2)
    parser.add_argument("--window-seconds", type=float, default=4)
    args = parser.parse_args()
    if args.index:
        if not args.question or args.mode == "both" or args.output or args.track:
            parser.error("--index requires --question and accepts one --mode. Supply tracks when indexing.")
        if not args.index.is_file():
            parser.error(f"Index not found: {args.index}")
    else:
        if not args.video.is_file() or not args.output or args.output.exists():
            parser.error("Use an existing --video and a new --output directory.")
        args.mode = args.mode or ("both" if args.track else "clean")
        if args.mode in ("both", "tracked") and not args.track:
            parser.error("Tracked mode requires at least one --track OBJECT RESULTS_JSON.")
        if (not math.isfinite(args.start) or args.start < 0
                or args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0)
                or not all(math.isfinite(x) and x > 0 for x in (args.sample_fps, args.window_seconds))
                or args.sample_fps * args.window_seconds > 12):
            parser.error("Use positive sampling and duration settings and at most 12 clean frames per window.")

    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.reasoning.vlm import VisionLanguageModel

    try:
        vlm = VisionLanguageModel(model_name=args.model)
        path = args.index or build_index(args, vlm)
        print(f"Index: {path}")
        if args.question:
            mode = None if args.mode == "both" else args.mode
            print(json.dumps(answer_question(vlm, path, args.question, mode), indent=2, ensure_ascii=False))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Scene command failed: {exc}\n")


if __name__ == "__main__":
    main()
