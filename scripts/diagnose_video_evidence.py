"""Compare sparse-selected frames with visually annotated event frames."""
from __future__ import annotations

import argparse
import math
from pathlib import Path, PureWindowsPath
import subprocess
import sys

import cv2

if __package__:
    from .answer_track_timeline import observe_window, question_time, read_json, save_json, save_source_frames, window_frames
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from answer_track_timeline import observe_window, question_time, read_json, save_json, save_source_frames, window_frames


def nearest_source_frame(seconds, fps, count):
    frame = round(seconds * fps)
    if not 0 <= frame < count:
        raise ValueError(f"Reference timestamp is outside the video: {seconds:g} s")
    return frame


def covers_pair(rows, before, after, tolerance):
    # The same window has to provide distinct, ordered frames for the two sides.
    support_before = [row["frame_index"] for row in rows if abs(row["timestamp"] - before) <= tolerance]
    support_after = [row["frame_index"] for row in rows if abs(row["timestamp"] - after) <= tolerance]
    return bool(support_before and support_after and min(support_before) < max(support_after))


def scan_candidates(args):
    if args.candidates:
        return args.candidates.resolve()
    scanner = Path(__file__).resolve().with_name("scan_scene_candidates.py")
    out = args.output / "sparse_scan"
    command = [
        sys.executable, "-X", "utf8", "-u", str(scanner), "--video", str(args.video),
        "--text", args.object, "--checkpoint", str(args.checkpoint), "--output", str(out),
        "--sample-seconds", str(args.sample_seconds), "--window-seconds", str(args.window_seconds),
        "--max-track-windows", str(args.max_track_windows),
    ]
    log = args.output / "sparse_scan.log"
    print(f"Running SAM 3.1 sparse scan. Log: {log}", flush=True)
    with log.open("x", encoding="utf-8") as stream:
        completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise ValueError(f"The sparse scan exited with code {completed.returncode}. See {log}")
    return out / "candidates.json"


def load_windows(path, candidates, target_time):
    windows = []
    for row in candidates["windows"]:
        if row["status"] != "tracked":
            continue
        manifest = read_json(path.parent / row["track_manifest"])
        if manifest["frames"]:
            windows.append((row["window_id"], manifest))
    if target_time is None or not windows:
        return windows

    def distance(entry):
        rows = entry[1]["frames"]
        return max(rows[0]["timestamp"] - target_time, target_time - rows[-1]["timestamp"], 0)

    closest = min(map(distance, windows))
    return [entry for entry in windows if distance(entry) == closest] if closest <= 0.5 else []


def ask(model, capture, rows, size, out, question):
    frames = save_source_frames(capture, rows, size, out)
    info = observe_window(model, frames, [], question, None)
    return {
        "inputs": [{key: frame[key] for key in ("source_frame_index", "timestamp", "image_path")}
                   for frame in frames],
        **info,
    }


def evaluate(args, make_model):
    video = args.video.resolve()
    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not capture.isOpened() or not all(math.isfinite(x) and x > 0 for x in (fps, frame_count)):
            raise ValueError(f"Could not read the video and frame rate: {video}")
        count = round(frame_count)
        reference_times = sorted([args.before, *args.oracle_frame, args.after])
        reference_indices = [nearest_source_frame(value, fps, count) for value in reference_times]
        if len(set(reference_indices)) != len(reference_indices):
            raise ValueError("Choose reference timestamps that resolve to distinct source frames.")
        # Release the decoder during the SAM subprocess, then reopen for the QA arms.
        capture.release()
        args.output.mkdir(parents=True)
        (args.output / "frames").mkdir()
        path = scan_candidates(args)
        candidates = read_json(path)
        if (video.name.casefold() != PureWindowsPath(candidates["source_video"]).name.casefold()
                or not math.isclose(fps, candidates["source_fps"], abs_tol=0.05)):
            raise ValueError("The supplied candidate scan is for a different video or frame rate.")
        if candidates["object_phrase"].strip().casefold() != args.object.strip().casefold():
            raise ValueError("The object phrase does not match the supplied candidate scan.")
        target_time = question_time(args.question)
        windows = load_windows(path, candidates, target_time)
        scan_interval = candidates["requested_scan_interval_seconds"]
        nearby_samples = [
            {"timestamp": row["timestamp"], "source_frame_index": row["frame_index"],
             "candidate_ids": [item["candidate_id"] for item in row["candidates"]]}
            for row in candidates["samples"]
            if args.before - scan_interval / 2 <= row["timestamp"] <= args.after + scan_interval / 2
        ]
        report = {
            "question": args.question,
            "object_phrase": args.object,
            "reference_answer_for_review": args.reference,
            "annotated_before_seconds": args.before,
            "annotated_after_seconds": args.after,
            "time_match_tolerance_seconds": args.tolerance,
            "candidate_manifest": str(path),
            "sparse_samples_near_event": nearby_samples,
            "tracked_windows_with_reference_pair": [
                name for name, manifest in windows
                if covers_pair(manifest["frames"], args.before, args.after, args.tolerance)
            ],
            "sampled_windows_with_reference_pair": [],
            "sparse_window_qa": [],
        }
        save_json(args.output / "diagnosis.json", report)

        if not capture.open(str(video)):
            raise OSError(f"Could not reopen {video}")
        model = make_model()
        width = round(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if min(width, height) <= 0:
            raise ValueError("The video decoder did not report a usable image size.")
        scale = min(1, 1024 / max(width, height))
        size = tuple(windows[0][1]["processed_size_wh"]) if windows else (
            max(1, round(width * scale)), max(1, round(height * scale)),
        )
        if any(tuple(manifest["processed_size_wh"]) != size for _, manifest in windows):
            raise ValueError("Tracked windows disagree on image size.")
        for name, manifest in windows:
            rows = window_frames(manifest, target_time)
            if covers_pair(rows, args.before, args.after, args.tolerance):
                report["sampled_windows_with_reference_pair"].append(name)
            print(f"Sparse evidence: {name} ({len(rows)} clean frames)", flush=True)
            answer = ask(model, capture, rows, size, args.output, args.question)
            report["sparse_window_qa"].append({"window_id": name, **answer})
            save_json(args.output / "diagnosis.json", report)

        print(f"Annotated evidence: {len(reference_indices)} clean frames", flush=True)
        oracle = [{"frame_index": index, "timestamp": index / fps} for index in reference_indices]
        report["annotated_frame_qa"] = ask(model, capture, oracle, size, args.output, args.question)
        save_json(args.output / "diagnosis.json", report)

        print("Tracked windows with both reference moments:",
              ", ".join(report["tracked_windows_with_reference_pair"]) or "none")
        print("Sampled QA windows with both reference moments:",
              ", ".join(report["sampled_windows_with_reference_pair"]) or "none")
        print(f"Compare the responses and cited frames in {args.output / 'diagnosis.json'}")
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--object", required=True, help="SAM detection phrase.")
    parser.add_argument("--question", required=True)
    parser.add_argument("--before", type=float, required=True, help="Known before-state timestamp in seconds.")
    parser.add_argument("--after", type=float, required=True, help="Known after-state timestamp in seconds.")
    parser.add_argument("--oracle-frame", type=float, action="append", default=[],
                        help="Optional additional known evidence timestamp between before and after.")
    parser.add_argument("--reference", help="Expected answer for human review. Never sent to the model.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, help="Reuse an existing sparse candidates.json and its tracks.")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/sam3.1_multiplex.pt"))
    parser.add_argument("--sample-seconds", type=float, default=2)
    parser.add_argument("--window-seconds", type=float, default=3)
    parser.add_argument("--max-track-windows", type=int, default=6)
    parser.add_argument("--tolerance", type=float, default=0.25, help="Reference time matching tolerance in seconds.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    args = parser.parse_args()
    if not args.video.is_file() or args.output.exists() or not args.object.strip() or not args.question.strip():
        parser.error("Use an existing video, nonempty prompts and a new output directory.")
    if not all(math.isfinite(value) for value in [args.before, args.after, *args.oracle_frame]):
        parser.error("Reference timestamps must be finite.")
    if not 0 <= args.before < args.after or len(args.oracle_frame) > 4 or any(
        not args.before < value < args.after for value in args.oracle_frame
    ):
        parser.error("Use --before < --after and at most four additional timestamps between them.")
    if not all(math.isfinite(value) and value > 0 for value in (args.tolerance, args.sample_seconds, args.window_seconds)):
        parser.error("Sampling, window length and tolerance must be finite and positive.")
    if args.max_track_windows < 1:
        parser.error("--max-track-windows must be positive.")
    if args.candidates and not args.candidates.is_file():
        parser.error(f"Candidate manifest not found: {args.candidates}")
    if not args.candidates and not args.checkpoint.is_file():
        parser.error(f"SAM checkpoint not found: {args.checkpoint}")
    args.video = args.video.resolve()
    args.output = args.output.resolve()

    from src.reasoning.vlm import VisionLanguageModel

    try:
        evaluate(args, lambda: VisionLanguageModel(model_name=args.model))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Evidence diagnostic failed: {exc}\n")


if __name__ == "__main__":
    main()
