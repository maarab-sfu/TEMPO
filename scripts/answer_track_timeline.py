"""Answer a video question using tracked windows and cited source frames."""
from __future__ import annotations

import argparse
import inspect
import json
import math
from pathlib import Path, PureWindowsPath
import re
import subprocess
import sys

import cv2

if __package__:
    from .describe_scene_windows import citations, frame_legend, parse_json_object, question_time
    from .link_scene_tracklets import read_json, video_frames
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from describe_scene_windows import citations, frame_legend, parse_json_object, question_time
    from link_scene_tracklets import read_json, video_frames


FRAMES_PER_WINDOW = 6
MAX_CLAIMS_PER_WINDOW = 3


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")


def spread(items, count):
    if len(items) <= count:
        return list(items)
    if count == 1:
        return [items[len(items) // 2]]
    return [items[round(i * (len(items) - 1) / (count - 1))] for i in range(count)]


def window_frames(manifest, target_time):
    rows = sorted(manifest["frames"], key=lambda row: row["frame_index"])
    if target_time is not None:
        # Spread evidence on either side of the requested time while staying local.
        nearby = [row for row in rows if abs(row["timestamp"] - target_time) <= 0.75]
        if nearby:
            rows = nearby
    return spread(rows, FRAMES_PER_WINDOW)


def selected_windows(report, identity, target_time):
    entries = []
    for window in report["windows"]:
        assignments = {row["candidate_id"]: row for row in window["assignments"]
                       if identity is None or row["global_id"] == identity}
        if not assignments:
            continue
        path = Path(window["source_track_manifest"])
        manifest = read_json(path)
        if manifest["window"]["window_id"] != window["window_id"]:
            raise ValueError(f"Track manifest does not match {window['window_id']}: {path}")
        if manifest["frames"]:
            entries.append((window, manifest, assignments))
    if not entries:
        raise ValueError(f"No tracked windows for {identity or 'this video'}")
    if target_time is None:
        return entries

    def distance(entry):
        rows = entry[1]["frames"]
        return max(rows[0]["timestamp"] - target_time, target_time - rows[-1]["timestamp"], 0)

    nearest = min(map(distance, entries))
    # Keep covered windows, or their nearest endpoint if it's less than half a
    # second away. Report unsupported times without asking the model to extrapolate.
    return [entry for entry in entries if distance(entry) == nearest] if nearest <= 0.5 else []


def save_source_frames(capture, rows, size, output):
    frames = []
    for row, (index, image) in zip(
        rows, video_frames(capture, [row["frame_index"] for row in rows], size), strict=True,
    ):
        path = output / "frames" / f"{index:08d}.jpg"
        if not path.is_file():
            ok, data = cv2.imencode(".jpg", image)
            if not ok:
                raise OSError(f"Could not encode frame {index}")
            data.tofile(path)
        frames.append({"source_frame_index": index, "timestamp": row["timestamp"],
                       "image_path": str(path.resolve()), "is_clean": True})
    return frames


def track_hints(rows, size, assignments):
    width, height = size
    hints = []
    for number, row in enumerate(rows, start=1):
        for item in row["objects"]:
            match = assignments.get(item["candidate_id"])
            if not match or not item["mask_present"] or not item.get("bbox_xyxy"):
                continue
            box = [round(100 * value / length, 1)
                   for value, length in zip(item["bbox_xyxy"], (width, height, width, height), strict=True)]
            hints.append({"frame": number, "identity": match["global_id"],
                          "link_status": match["status"], "box_xyxy_percent": box,
                          "possible_appearance_shift": bool(match["possible_appearance_shift_frame_indices"])})
    return hints


def nearby_pairs(rows, anchor, assignments, target_time):
    """Propose at most one before/after option on either side of the anchor."""
    by_index = {row["frame_index"]: row for row in rows}
    anchor_row = by_index[anchor]

    def centers(row):
        return {
            item["candidate_id"]: ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            for item in row["objects"]
            if item["candidate_id"] in assignments and item["mask_present"]
            and (box := item.get("bbox_xyxy"))
        }

    base = centers(anchor_row)
    best = {}
    for row in rows:
        delta = row["timestamp"] - anchor_row["timestamp"]
        if not 0 < abs(delta) <= 1.0:
            continue
        if target_time is not None and abs(row["timestamp"] - target_time) > 1.0:
            continue
        nearby = centers(row)
        common = nearby.keys() & base.keys()
        if not common:
            continue
        distance = max(math.dist(base[key], nearby[key]) for key in common)
        score = (distance, abs(delta))
        direction = delta > 0
        if direction not in best or score > best[direction][0]:
            best[direction] = (score, row)
    ranked = sorted(best.values(), key=lambda entry: entry[0], reverse=True)
    return [sorted((anchor_row, row), key=lambda frame: frame["frame_index"]) for _, row in ranked]


def no_claim(text):
    return not text or bool(re.match(
        r"^(?:none\b|no (?:event|observation)\b|insufficient\b|"
        r"(?:i |we )?(?:cannot|can't|could not) (?:tell|determine|confirm)\b)",
        text, flags=re.IGNORECASE,
    ))


def ground_claim(model, frames, claim, question, minimum, scope="", *, pair_check=False):
    instructions = (
        "Check whether the proposed answer is actually supported, including the exact object "
        "asked about and any color, identity, or action it names. Reject it if it describes "
        "another object or if all parts of the claim are not visible. "
        "An object going out of view is insufficient evidence that it was dropped, "
        "put down, or stopped moving. "
        + (
            "Decide whether these two images together show the claimed action or change. "
            "A continuing action can be supported by distinct moments showing its progression. "
            "A single pose or a change attributable only to camera motion is insufficient. "
            if pair_check else
            "For a change, choose frames showing the before and after states. "
            "Choose the smallest sufficient set. "
        )
        + scope
        + f"\nOriginal question: {question}\nProposed answer: {claim}\n"
    )
    if "frame_labels" in inspect.signature(model.answer_video_frames).parameters:
        labels = "ABCDEFGH"[:len(frames)]
        raw = model.answer_video_frames(
            frames, instructions + (
                "Reply A B if the two images jointly support the claim, or NONE otherwise."
                if pair_check else "Reply with the supporting image letters in order, or NONE."
            ),
            max_new_tokens=20, frame_labels=labels,
        )
        value = raw.strip().upper()
        if not re.fullmatch(r"[A-H](?:[ ,]+[A-H])*", value):
            return [], raw
        numbers = [labels.find(letter) + 1 for letter in re.findall(r"[A-H]", value)]
    else:
        raw = model.answer_video_frames(
            frames, instructions + (
                'Return {"frames":[1,2]} if both images jointly support the claim, or {"frames":[]} otherwise.'
                if pair_check else 'Return only {"frames":[1,2]} or {"frames":[]} if unsupported.'
            ),
            max_new_tokens=48,
        )
        try:
            numbers = parse_json_object(raw).get("frames")
        except (ValueError, TypeError):
            return [], raw
    return citations(numbers, frames, minimum), raw


def sampled_pairs(frames, hints, anchor, identity):
    """Try distant comparisons, then nearby ones if the object left view."""
    indices = [frame["source_frame_index"] for frame in frames]
    anchor_pos = indices.index(anchor)
    eligible = range(len(frames))
    if identity:
        eligible = sorted({hint["frame"] - 1 for hint in hints if hint["identity"] == identity})
    earlier = [pos for pos in eligible if indices[pos] < anchor]
    later = [pos for pos in eligible if indices[pos] > anchor]
    partners = sorted(
        [*earlier[:1], *later[-1:]],
        key=lambda pos: (-abs(indices[pos] - anchor), indices[pos]),
    )
    neighbors = [*earlier[-1:], *later[:1]]
    for partner in dict.fromkeys([*partners, *neighbors]):
        positions = sorted((anchor_pos, partner))
        remap = {pos + 1: number for number, pos in enumerate(positions, start=1)}
        yield [frames[pos] for pos in positions], [
            {**hint, "frame": remap[hint["frame"]]} for hint in hints if hint["frame"] in remap
        ]


def proposed_claims(raw):
    """Read typed observations and recover separate sentences from plain replies."""
    seen = set()
    boundary = r"(?<=[.!?])\s+(?!\[)|\s*[,;]?\s+\b(?:and\s+)?then\s+"
    for line in raw.splitlines():
        for part in re.split(boundary, line, flags=re.IGNORECASE):
            part = re.sub(r"^\s*(?:[-*]+\s*|\d+[.)]\s+)", "", part).strip("* ")
            match = re.match(r"^(CHANGE|VISIBLE|INFERENCE)\s*:\s*(.*)", part, flags=re.IGNORECASE)
            kind, claim = (match[1].lower(), match[2].strip("* ")) if match else ("change", part)
            claim = re.sub(r"^then\b[, ]*", "", claim, flags=re.IGNORECASE)
            if kind == "inference" or no_claim(claim):
                continue
            labels = re.findall(r"\[(G[1-9][0-9]*)\]", claim, flags=re.IGNORECASE)
            claim = re.sub(r"\s*\[G[1-9][0-9]*\]", "", claim, flags=re.IGNORECASE).strip()
            claim = re.sub(r"\s*\[(?:[0-9]+|none)\]\s*[.!]?\s*$", "", claim, flags=re.IGNORECASE)
            key = claim.rstrip(".!?").casefold(), tuple(sorted(set(label.upper() for label in labels)))
            if claim and key not in seen:
                seen.add(key)
                yield kind, claim, labels
                if len(seen) == MAX_CLAIMS_PER_WINDOW:
                    return


def verify_claim(model, frames, hints, question, identity, kind, claim, labels, refine):
    def scope_for(frame_hints):
        if not identity:
            return ""
        positions = [hint for hint in frame_hints if hint["identity"] == identity]
        return f"Verify that the claim is about {identity} at these frame locations: " + json.dumps(positions)

    evidence, attribution = ground_claim(
        model, frames, claim, question, 1, scope_for(hints),
    )
    diagnostics = {"claim": claim, "kind": kind, "raw_attribution": attribution, "pair_checks": []}
    minimum = 2 if kind == "change" else 1
    if kind == "change" and len(evidence) == 1:
        anchor = evidence[0]["source_frame_index"]
        sources = [("sampled", sampled_pairs(frames, hints, anchor, identity))]
        if refine is not None:
            sources.append(("additional", refine(anchor)))
        checked = set()
        for source, pairs in sources:
            for pair, pair_hints in pairs:
                indices = tuple(frame["source_frame_index"] for frame in pair)
                if indices in checked:
                    continue
                checked.add(indices)
                pair_evidence, vote = ground_claim(
                    model, pair, claim, question, 2, scope_for(pair_hints), pair_check=True,
                )
                diagnostics["pair_checks"].append({
                    "frame_indices": list(indices), "source": source,
                    "raw_attribution": vote, "accepted": bool(pair_evidence),
                })
                if pair_evidence:
                    frames, hints, evidence = pair, pair_hints, pair_evidence
                    break
            if len(evidence) >= minimum:
                break
    if len(evidence) < minimum:
        return {"status": "unverified", "events": [], **diagnostics}

    cited = {entry["source_frame_index"] for entry in evidence}
    candidates = {
        hint["identity"]: hint["link_status"] for hint in hints
        if frames[hint["frame"] - 1]["source_frame_index"] in cited
    }
    requested_labels = [identity] if identity else [label.upper() for label in labels]
    linked = {label: candidates[label] for label in requested_labels if label in candidates}
    if identity and identity not in linked:
        return {"status": "unverified_identity", "events": [], **diagnostics}
    return {"status": "observed", **diagnostics, "events": [
        {"claim": claim, "kind": kind, "identities": list(linked), "link_statuses": linked,
         "candidate_track_ids": list(candidates), "evidence": evidence}
    ]}


def observe_window(model, frames, hints, question, identity, refine=None):
    scope = f"Only describe the object marked {identity}. " if identity else ""
    prompt = (
        "Find the specific object named in the question, including its color if specified. "
        f"Report up to {MAX_CLAIMS_PER_WINDOW} directly visible observations that answer the question. "
        "Write each observation as a separate sentence on its own line. Name the object "
        "in every sentence. Use CHANGE: for an action or change across images and VISIBLE: "
        "for a state that one image can show. Separate consecutive actions into different "
        "lines. If an object or its carrier goes out of view, report the last visible state "
        "without guessing what happens afterward. A missing tracking box alone does not "
        "show that an object leaves. Check the images. If nothing relevant is visible, "
        "reply NONE. You may end each line with its track ID in brackets. "
        + scope
        + f"\nQuestion: {question}\n{frame_legend(frames)}\nTracking hints: {json.dumps(hints)}"
    )
    raw = model.answer_video_frames(frames, prompt, max_new_tokens=160)
    verified = [
        verify_claim(model, frames, hints, question, identity, kind, claim, labels, refine)
        for kind, claim, labels in proposed_claims(raw)
    ]
    events = [event for result in verified for event in result["events"]]
    if events:
        status = "observed"
    elif any(result["status"] == "unverified_identity" for result in verified):
        status = "unverified_identity"
    else:
        status = "unverified" if verified else "insufficient"
    result = {"status": status, "events": events, "raw_observation": raw}
    if verified:
        result["raw_attribution"] = verified[0]["raw_attribution"]
        result["pair_checks"] = [
            {**check, "claim": claim["claim"]}
            for claim in verified for check in claim["pair_checks"]
        ]
        result["claim_checks"] = [
            {key: value for key, value in claim.items() if key != "events"}
            for claim in verified
        ]
    return result


def summarize_timeline(timeline):
    """Present each accepted claim with its original evidence and identity status."""
    windows = timeline["windows"]
    observations, evidence, statuses, seen = [], {}, {}, set()
    for window in windows:
        for event in window["events"]:
            frames = {entry["source_frame_index"]: entry for entry in event["evidence"]}
            if len(frames) < (2 if event["kind"] == "change" else 1):
                continue
            citations_for_event = [frames[i] for i in sorted(frames)]
            key = (event["claim"].casefold(), tuple(sorted(frames)), tuple(sorted(event["identities"])))
            if key in seen:
                continue
            seen.add(key)
            observations.append({**event, "window_id": window["window_id"], "evidence": citations_for_event})
            evidence.update(frames)
            for identifier, status in event["link_statuses"].items():
                statuses.setdefault(identifier, set()).add(status)
    observations.sort(key=lambda event: event["evidence"][0]["source_frame_index"])

    statements = []
    for event in observations:
        first, last = event["evidence"][0]["timestamp"], event["evidence"][-1]["timestamp"]
        time = f"{first:.3f} s" if first == last else f"{first:.3f}–{last:.3f} s"
        statement = f"{time} — {event['claim']}"
        if not statement.endswith((".", "!", "?")):
            statement += "."
        statements.append(statement)
    if len(windows) > 1 and len({event["window_id"] for event in observations}) == 1:
        statements.append("The other reviewed windows yielded no supported observation.")
    elif len({event["window_id"] for event in observations}) > 1:
        statements.append("These are separate window observations. Continuity across gaps is uncertain.")

    return {
        "question": timeline["question"], "requested_identity": timeline["requested_identity"],
        "status": "cited" if observations else "insufficient",
        "answer": "\n".join(statements) if observations else
                  "The reviewed tracking windows did not establish an answer.",
        "evidence": [evidence[i] for i in sorted(evidence)],
        "observations": observations,
        "identity_evidence": {identifier: sorted(values) for identifier, values in statuses.items()},
        "coverage": {
            "windows_reviewed": len(windows), "tracked_windows": timeline["tracked_window_count"],
            "windows_with_observations": len({event["window_id"] for event in observations}),
            "scope": "Sampled frames in the reviewed tracking windows.",
        },
    }


def track_result_events(rows, object_name, width, height, stride):
    """Describe detections and visibility gaps directly from saved SAM masks."""
    def detected(row):
        return row["bbox_xyxy"] is not None and row["track_id"] is not None

    def evidence(row):
        return {"source_frame_index": row["frame_index"], "timestamp": row["timestamp"],
                "bbox_xyxy": row["bbox_xyxy"], "track_id": row["track_id"]}

    def edge_distances(row):
        x1, y1, x2, y2 = row["bbox_xyxy"]
        return (y1, height - y2, x1, width - x2)

    detections = [i for i, row in enumerate(rows) if detected(row)]
    events = []
    for left, right in zip(detections, detections[1:]):
        if right == left + 1:
            continue
        last, first = rows[left], rows[right]
        if first["frame_index"] - last["frame_index"] != stride * (right - left):
            continue
        previous = rows[left - 1] if left else None
        following = rows[right + 1] if right + 1 < len(rows) else None
        related = last["track_id"] in (first["track_id"], first.get("candidate_previous_track_id"))
        middle = rows[(left + right) // 2]
        selected = [last, middle, first]
        claim = f"Tracking detected the {object_name} before a gap and reported a detection afterward."
        if not related:
            claim += " The tracker did not link the two detections."
        if (
            related and previous and following and detected(previous) and detected(following)
            and previous["track_id"] == last["track_id"] and following["track_id"] == first["track_id"]
            and last["frame_index"] - previous["frame_index"] == stride
            and following["frame_index"] - first["frame_index"] == stride
        ):
            before, leaving, returning, after = (
                edge_distances(row) for row in (previous, last, first, following)
            )
            margin = max(2, round(min(width, height) * 0.01))
            matching_edges = [
                edge for i, edge in enumerate(("top", "bottom", "left", "right"))
                if 0 <= leaving[i] <= margin and 0 <= returning[i] <= margin
                and before[i] > leaving[i] and after[i] > returning[i]
            ]
            if len(matching_edges) == 1:
                edge = matching_edges[0]
                claim = (
                    f"The {object_name} moves toward the {edge} edge, goes undetected, "
                    f"and appears to return through the {edge} edge. "
                    "The track is consistent with leaving and re-entering the frame."
                )
                selected = [previous, *selected, following]
        events.append({
            "claim": claim, "kind": "change", "identities": [], "link_statuses": {},
            "undetected_frame_interval": [rows[left + 1]["frame_index"], rows[right - 1]["frame_index"]],
            "evidence": [evidence(row) for row in selected],
        })

    if not events and detections:
        last = rows[detections[-1]]
        events.append({"claim": f"The tracker detected the {object_name} in this frame.",
                       "kind": "visible", "identities": [], "link_statuses": {},
                       "evidence": [evidence(last)]})
    return events


def summarize_track_results(path, video_override):
    report = read_json(path)
    video = video_override or Path(report["source_video"])
    if not video.is_file() or video.name.casefold() != PureWindowsPath(report["source_video"]).name.casefold():
        raise ValueError("Provide the same source video with --video if it moved.")
    capture = cv2.VideoCapture(str(video))
    try:
        width, height = (int(capture.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or min(width, height) < 1 or not math.isclose(fps, report["source_fps"], abs_tol=0.05):
            raise ValueError("Could not read matching video dimensions and frame rate.")
    finally:
        capture.release()

    rows, stride = report["frames"], report["stride"]
    indices = [row["frame_index"] for row in rows]
    if not rows or sorted(set(indices)) != indices or type(stride) is not int or stride < 1:
        raise ValueError("Expected sorted, unique source frames and a positive stride.")
    object_name = report.get("redetect_text") or report.get("text_prompt") or "tracked object"
    events = track_result_events(rows, object_name, width, height, stride)
    result = summarize_timeline({
        "question": f"What does the tracking show for the {object_name}?",
        "requested_identity": None, "tracked_window_count": 1,
        "windows": [{"window_id": "sam_track", "events": events}],
    })
    result["coverage"]["scope"] = "Saved SAM detections and sampled frames without a mask."
    result["track_results"] = str(path.resolve())
    result["source_video"] = str(video.resolve())
    return result


def answer_with_auto_track(args, target_time):
    """Find a text seed near the question time and track that local window."""
    start = max(0.0, target_time - args.window_seconds / 2)
    track_output = args.output / "sam_track"
    tracker = Path(__file__).resolve().with_name("track_scene_sam31.py")
    command = [
        sys.executable, "-u", str(tracker), "--video", str(args.video),
        "--checkpoint", str(args.checkpoint), "--output", str(track_output),
        "--text", args.track_object, "--redetect-text", args.track_object,
        "--start", str(start), "--seconds", str(args.window_seconds),
        "--stride", "1", "--resolution", str(args.resolution),
        "--threshold", str(args.detection_threshold),
    ]
    args.output.mkdir(parents=True)
    log = args.output / "sam_track.log"
    print(f"Tracking the {args.track_object} near {target_time:g} s. Log: {log}", flush=True)
    with log.open("x", encoding="utf-8") as stream:
        completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise ValueError(f"Automatic SAM tracking exited with code {completed.returncode}. See {log}")

    manifest = track_output / "results.json"
    result = summarize_track_results(manifest, args.video)
    report = read_json(manifest)
    result["question"] = args.question
    result["target_time"] = target_time
    result["automatic_seed"] = {
        "object_phrase": args.track_object,
        "source_frame_index": report["seed_frame_index"],
        "detection_score": report["seed_detection_score"],
        "probed_frame_indices": report["detection_frame_indices"],
    }
    result["coverage"]["reviewed_interval"] = [report["frames"][0]["timestamp"], report["frames"][-1]["timestamp"]]
    if report["seed_frame_index"] is None:
        result["answer"] = f"SAM did not find a seed for the {args.track_object} in the reviewed window."
    return result


def run(args, make_model):
    report = read_json(args.identities)
    video = args.video or Path(report["source_video"])
    if not video.is_file() or video.name.casefold() != PureWindowsPath(report["source_video"]).name.casefold():
        raise ValueError("Provide the same source video with --video if it moved.")
    candidates = read_json(Path(report["source_candidates"]))
    target_time = question_time(args.question)
    windows = selected_windows(report, args.identity, target_time)
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isclose(fps, candidates["source_fps"], abs_tol=0.05):
            raise ValueError("Could not open the source video or its frame rate differs from the scan.")
        args.output.mkdir(parents=True)
        (args.output / "frames").mkdir()
        timeline = {
            "source_video": str(video.resolve()), "question": args.question, "target_time": target_time,
            "requested_identity": args.identity, "sparse_sample_count": candidates["sample_count"],
            "tracked_window_count": len(report["windows"]), "windows": [],
        }
        model = None
        if windows:
            model = make_model()
        for window, manifest, assignments in windows:
            rows = window_frames(manifest, target_time)
            size = tuple(manifest["processed_size_wh"])
            frames = save_source_frames(cap, rows, size, args.output)
            hints = track_hints(rows, size, assignments)
            print(f"{window['window_id']}: {len(frames)} frames, {len(hints)} tracking hints", flush=True)
            reviewed = {frame["source_frame_index"]: frame["timestamp"] for frame in frames}

            def refine(anchor):
                for pair in nearby_pairs(manifest["frames"], anchor, assignments, target_time):
                    pair_frames = save_source_frames(cap, pair, size, args.output)
                    reviewed.update({frame["source_frame_index"]: frame["timestamp"] for frame in pair_frames})
                    yield pair_frames, track_hints(pair, size, assignments)

            observations = (observe_window(model, frames, hints, args.question, args.identity, refine)
                            if hints else {"status": "insufficient", "events": []})
            timeline["windows"].append({
                "window_id": window["window_id"],
                "reviewed_interval": [min(reviewed.values()), max(reviewed.values())],
                "reviewed_frame_indices": sorted(reviewed),
                **observations,
            })
            save_json(args.output / "timeline.json", timeline)
        save_json(args.output / "timeline.json", timeline)
        result = summarize_timeline(timeline)
        save_json(args.output / "answer.json", result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--identities", type=Path)
    source.add_argument("--timeline", type=Path, help="Summarize saved observations without running Qwen.")
    source.add_argument("--track-results", type=Path, help="Summarize a saved SAM tracking results.json.")
    source.add_argument("--track-object", help="Detect and track an object near the question time.")
    parser.add_argument("--question")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--identity", help="Optional provisional track ID, e.g. G6.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/sam3.1_multiplex.pt"))
    parser.add_argument("--window-seconds", type=float, default=3.0)
    parser.add_argument("--resolution", type=int, default=1008)
    parser.add_argument("--detection-threshold", type=float, default=0.35)
    args = parser.parse_args()
    if args.identity:
        args.identity = args.identity.upper()
        if not re.fullmatch(r"G[1-9][0-9]*", args.identity):
            parser.error("Use a track ID such as G6 for --identity.")
    if args.output.exists():
        parser.error("Choose a new output directory.")
    if args.timeline and any((args.question, args.identity, args.video)):
        parser.error("The saved timeline already contains the question, identity, and video.")
    if args.identities and not (args.question or "").strip():
        parser.error("--identities requires a nonempty --question.")
    if args.track_results and (args.question is not None or args.identity):
        parser.error("--track-results describes the tracked object's visibility and does not take --question or --identity.")
    target_time = None
    if args.track_object is not None:
        args.track_object = args.track_object.strip()
        if not args.track_object or args.identity or not args.video or not args.video.is_file():
            parser.error("--track-object requires a nonempty object phrase and an existing --video.")
        if not args.checkpoint.is_file():
            parser.error(f"SAM checkpoint not found: {args.checkpoint}")
        target_time = question_time(args.question or "")
        if target_time is None or not math.isfinite(target_time):
            parser.error('Include a target time in --question, such as "around 17 seconds".')
        if (not math.isfinite(args.window_seconds) or args.window_seconds <= 0
                or args.resolution < 1 or not 0 <= args.detection_threshold <= 1):
            parser.error("Use a positive duration and resolution and a detection threshold from 0 to 1.")

    try:
        if args.identities:
            from src.reasoning.vlm import VisionLanguageModel

            run(args, lambda: VisionLanguageModel(model_name=args.model))
            return
        if args.track_object:
            result = answer_with_auto_track(args, target_time)
        else:
            result = (summarize_timeline(read_json(args.timeline)) if args.timeline else
                      summarize_track_results(args.track_results, args.video))
            args.output.mkdir(parents=True)
        save_json(args.output / "answer.json", result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Timeline QA failed: {exc}\n")


if __name__ == "__main__":
    main()
