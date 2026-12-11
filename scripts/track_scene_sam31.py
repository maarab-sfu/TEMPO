"""Test a local SAM 3.1 checkpoint on one object in a short video window."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
from itertools import count

import cv2
import numpy as np
import torch
from torch.nn.functional import interpolate


REDETECT_DELAY_SECONDS = 0.20
REDETECT_INTERVAL_SECONDS = 0.25
MIN_APPEARANCE_SIMILARITY = 0.70
MIN_CANDIDATE_MARGIN = 0.08


@dataclass
class Sample:
    index: int
    timestamp: float
    image: np.ndarray
    timestamp_source: str


def read_window(path, start, seconds, stride):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video decoder did not report a usable FPS.")
        first = round(start * fps)
        stop = first + max(1, round(seconds * fps))
        if first and not capture.set(cv2.CAP_PROP_POS_FRAMES, first):
            raise ValueError(f"Could not seek to frame {first}.")
        samples = []
        for index in range(first, stop):
            ok, image = capture.read()
            if not ok:
                break
            if (index - first) % stride:
                continue
            decoder_time = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not math.isfinite(decoder_time) or decoder_time < 0 or (
                samples and decoder_time <= samples[-1].timestamp
            ) or (index > 0 and decoder_time == 0):
                timestamp, source = index / fps, "fps_fallback"
            else:
                timestamp, source = decoder_time, "decoder"
            samples.append(Sample(index, timestamp, image, source))
        if not samples:
            raise ValueError("No decodable frames in that window. Check --start.")
        return samples, fps
    finally:
        capture.release()


def pick_point(sample):
    window = f"Frame {sample.index} | Click inside the object, Enter to confirm"
    height, width = sample.image.shape[:2]
    scale = min(1.0, 1000 / width, 720 / height)
    image = cv2.resize(sample.image, (max(1, round(width * scale)), max(1, round(height * scale))))
    point = []

    def click(event, x, y, _flags, _data):
        if event == cv2.EVENT_LBUTTONDOWN:
            point[:] = [x, y]

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, click)
    try:
        while True:
            preview = image.copy()
            if point:
                cv2.drawMarker(preview, tuple(point), (0, 255, 255), cv2.MARKER_CROSS)
            cv2.imshow(window, preview)
            key = cv2.waitKey(30) & 255
            if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                raise ValueError("Point selection canceled.")
            if key in (10, 13) and point:
                return tuple(value / max(length - 1, 1)
                             for value, length in zip(point, image.shape[1::-1], strict=True))
    finally:
        cv2.destroyAllWindows()


def matches_seed_box(mask, box):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return False
    height, width = mask.shape
    a, b, c, d = xs.min() / width, ys.min() / height, (xs.max() + 1) / width, (ys.max() + 1) / height
    x1, y1, x2, y2 = box
    overlap = max(0, min(c, x2) - max(a, x1)) * max(0, min(d, y2) - max(b, y1))
    union = (c - a) * (d - b) + (x2 - x1) * (y2 - y1) - overlap
    return overlap / union >= 0.25


def find_text_seed(model, samples, start, text, resolution, threshold, fps, seed_box=None):
    detector = model.get_detector_context()
    tried = []
    last_probe = -math.inf
    stop = start + 1 if seed_box is not None else len(samples)
    for position in range(start, stop):
        sample = samples[position]
        if (sample.index - last_probe) / fps < 0.5:
            continue
        last_probe = sample.index
        tried.append(sample.index)
        image = detector.encode_image(sample.image, resolution)
        prompt = detector.encode_exemplars(image, text=text)
        masks, _, scores, _ = detector.generate_detections(
            image, prompt, detection_filter_threshold=threshold,
        )
        if not scores.numel():
            print(f"No '{text}' detected at {sample.timestamp:.2f}s.", flush=True)
            continue
        # Use one seed so the text and point runs test the same tracking task.
        for index in scores[0].argsort(descending=True).tolist():
            mask = masks[:, index:index + 1]
            if seed_box is not None:
                if not matches_seed_box(binary_mask(mask, sample), seed_box):
                    continue
            elif not bool((mask > 0).any()):
                continue
            return position, mask, float(scores[0, index]), tried
    return None, None, None, tried


def binary_mask(logits, sample):
    scaled = interpolate(logits.float(), size=sample.image.shape[:2],
                         mode="bilinear", align_corners=False)
    return (scaled[0, 0] > 0).cpu().numpy()


def mask_appearance(image, mask):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist([hsv], [0, 1, 2], mask.astype(np.uint8),
                             [12, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    return np.sqrt(histogram / histogram.sum())


def find_reentry(detector, encoding, text, threshold, sample, reference):
    prompt = detector.encode_exemplars(encoding, text=text)
    masks, _, scores, _ = detector.generate_detections(
        encoding, prompt, detection_filter_threshold=threshold,
    )
    candidates = []
    for index in scores[0].argsort(descending=True).tolist():
        logits = masks[:, index:index + 1]
        mask = binary_mask(logits, sample)
        if not mask.any():
            continue
        similarity = float(np.clip(reference @ mask_appearance(sample.image, mask), 0, 1))
        score = float(scores[0, index])
        candidates.append((0.75 * similarity + 0.25 * score, similarity, score, logits, mask))
    candidates.sort(key=lambda candidate: -candidate[0])

    # Multiple overlapping proposals for one region should count as one candidate.
    distinct = []
    for candidate in candidates:
        mask = candidate[4]
        if all(np.count_nonzero(mask & item[4]) / np.count_nonzero(mask | item[4]) < 0.65
               for item in distinct):
            distinct.append(candidate)

    report = {
        "status": "no_candidate",
        "candidates": [
            {"match_score": score, "appearance_similarity": similarity, "detection_score": detection}
            for score, similarity, detection, _, _ in distinct[:5]
        ],
    }
    if not distinct:
        return None, None, report
    best = distinct[0]
    if best[1] < MIN_APPEARANCE_SIMILARITY:
        report["status"] = "appearance_mismatch"
    elif len(distinct) > 1 and best[0] - distinct[1][0] < MIN_CANDIDATE_MARGIN:
        report["status"] = "ambiguous"
    else:
        report["status"] = "tentative_reentry"
        return best[3], best[4], report
    return None, None, report


def write_image(path, image):
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Could not encode {path}")
    encoded.tofile(path)


def save_result(output, sample, mask, phase, score, track_id=1, previous_id=None, probe=None):
    overlay = sample.image.copy()
    filename = f"{sample.index:08d}"
    overlay_path = f"overlays/{filename}.jpg"
    mask_path, box = None, None
    if mask is not None and mask.any():
        ys, xs = np.nonzero(mask)
        box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        overlay[mask] = 0.55 * overlay[mask] + 0.45 * np.array([0, 220, 255])
        cv2.rectangle(overlay, tuple(box[:2]), (box[2] - 1, box[3] - 1), (0, 220, 255), 1)
        mask_path = f"masks/{filename}.png"
        write_image(output / mask_path, mask.astype(np.uint8) * 255)
    status = "No mask"
    if mask_path:
        status = f"T{track_id}" if previous_id is None else f"T{track_id}? (was T{previous_id}?)"
    text = f"{sample.timestamp:.3f}s  f{sample.index}  {status}"
    cv2.putText(overlay, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
    cv2.putText(overlay, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    write_image(output / overlay_path, overlay)
    return {
        "frame_index": sample.index,
        "timestamp": round(sample.timestamp, 6),
        "timestamp_source": sample.timestamp_source,
        "phase": phase,
        "presence_logit": score,
        "track_id": track_id if mask_path else None,
        "candidate_previous_track_id": previous_id if mask_path else None,
        "reentry_probe": probe,
        "bbox_xyxy": box,
        "overlay": overlay_path,
        "mask": mask_path,
    }


@torch.inference_mode()
def run(args, samples, fps, model, point, seed):
    tracker = model.get_tracking_context()
    if not hasattr(tracker, "step_video_masking_multiplex"):
        raise ValueError("Load Meta’s sam3.1_multiplex.pt checkpoint for this test.")

    text_score, tried, seed_logits = None, [], None
    if args.text:
        seed, seed_logits, text_score, tried = find_text_seed(
            model, samples, seed, args.text, args.resolution, args.threshold, fps, args.seed_box
        )
    payload = {
        "source_video": str(args.video.resolve()),
        "backend": "MuggledSAM",
        "checkpoint": args.checkpoint.name,
        "source_fps": fps,
        "stride": args.stride,
        "resolution": args.resolution,
        "text_prompt": args.text,
        "detection_threshold": args.threshold if args.text else None,
        "point_xy_normalized": point,
        "seed_frame_index": samples[seed].index if seed is not None else None,
        "seed_detection_score": text_score,
        "detection_frame_indices": tried,
        "redetect_text": args.redetect_text,
        "reentry_events": [],
    }
    frames = {}
    output = args.output
    output.mkdir(parents=True)
    (output / "overlays").mkdir()
    (output / "masks").mkdir()
    if seed is None:
        for sample in samples:
            frames[sample.index] = save_result(output, sample, None, "no_text_seed", None)
    else:
        sample = samples[seed]
        encoding = tracker.encode_image(sample.image, args.resolution)
        if seed_logits is None:
            interactive = model.get_interactive_context()
            point_prompt = interactive.encode_prompts([], [point], [])
            candidates, predicted_iou = interactive.generate_masks(encoding, point_prompt)
            best = int(predicted_iou[0].argmax())
            seed_logits = candidates[:, best:best + 1]
        seed_mask = binary_mask(seed_logits, sample)
        if not seed_mask.any():
            raise ValueError("The seed prompt produced an empty mask. Try a clearer frame.")
        seed_memory = tracker.encode_prompt_memory_from_mask(encoding, seed_logits)
        del encoding, seed_logits
        frames[sample.index] = save_result(output, sample, seed_mask, "seed", None)
        print(f"Seed: frame {sample.index}, {sample.timestamp:.3f}s.", flush=True)
        detector = model.get_detector_context() if args.redetect_text else None
        reference = mask_appearance(sample.image, seed_mask) if detector is not None else None
        next_id = count(2)

        for phase, order in (
            ("forward", range(seed + 1, len(samples))),
            ("backward", range(seed - 1, -1, -1)),
        ):
            recent = deque(maxlen=6)
            prompt_memory = seed_memory
            last_seen = samples[seed]
            last_probe = None
            track_id, previous_id = 1, None
            for step, position in enumerate(order, start=1):
                sample = samples[position]
                encoding = tracker.encode_image(sample.image, args.resolution)
                logits, _, pointers, presence = tracker.step_video_masking_multiplex(
                    encoding, [prompt_memory], recent, num_multiplex_objects=1,
                )
                score = float(presence.reshape(-1)[0])
                mask = binary_mask(logits, sample) if score > 0 else None
                probe = None
                if mask is not None and mask.any():
                    last_seen = sample
                    recent.append(tracker.encode_frame_memory(encoding, logits, pointers, presence))
                elif detector is not None:
                    gap = abs(sample.index - last_seen.index) / fps
                    probe_elapsed = math.inf if last_probe is None else abs(sample.index - last_probe) / fps
                    if gap >= REDETECT_DELAY_SECONDS and probe_elapsed >= REDETECT_INTERVAL_SECONDS:
                        last_probe = sample.index
                        new_logits, mask, probe = find_reentry(
                            detector, encoding, args.redetect_text, args.threshold, sample, reference,
                        )
                        if new_logits is not None:
                            prompt_memory = tracker.encode_prompt_memory_from_mask(encoding, new_logits)
                            recent.clear()
                            previous_id, track_id = track_id, next(next_id)
                            payload["reentry_events"].append({
                                "frame_index": sample.index,
                                "timestamp": round(sample.timestamp, 6),
                                "last_seen_frame_index": last_seen.index,
                                "track_id": track_id,
                                "candidate_previous_track_id": previous_id,
                                "direction": phase,
                            })
                            last_seen = sample
                            print(f"{sample.timestamp:.3f}s: T{track_id} may be T{previous_id} returning.",
                                  flush=True)
                frames[sample.index] = save_result(
                    output, sample, mask, phase, score, track_id, previous_id, probe,
                )
                if step % 15 == 0:
                    print(f"{phase}: {step} frames, now at {sample.timestamp:.3f}s.", flush=True)

    payload["frames"] = [frames[index] for index in sorted(frames)]
    payload["reentry_events"].sort(key=lambda event: event["frame_index"])
    payload["frames_with_mask"] = sum(row["mask"] is not None for row in payload["frames"])
    manifest = output / "results.json"
    manifest.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {payload['frames_with_mask']}/{len(frames)} frames with masks to {output}.")
    if seed is None:
        print("No text seed found. Try the same window with --pick-point.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    prompts = parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--text")
    prompts.add_argument("--pick-point", action="store_true")
    prompts.add_argument("--point", nargs=2, type=float, metavar=("X", "Y"),
                         help="Normalized point coordinates from 0 to 1.")
    parser.add_argument("--start", type=float, default=0, help="Window start in source-video seconds.")
    parser.add_argument("--seconds", type=float, default=4, help="Window length in seconds.")
    parser.add_argument("--seed-time", type=float, help="Prompt frame time in the source video.")
    parser.add_argument("--seed-frame", type=int, help="Exact source frame for a verified text seed.")
    parser.add_argument("--seed-box", nargs=4, type=float, help="Normalized XYXY box for a verified text seed.")
    parser.add_argument("--stride", type=int, default=1, help="Process every Nth source frame.")
    parser.add_argument("--resolution", type=int, default=1008)
    parser.add_argument("--threshold", type=float, default=0.35, help="Text detection threshold.")
    parser.add_argument("--redetect-text", help="Enable re-entry search for this object phrase.")
    args = parser.parse_args()
    if not args.video.is_file() or not args.checkpoint.is_file():
        parser.error("Both --video and --checkpoint must point to existing files.")
    if args.output.exists():
        parser.error("Use a new --output directory for each run.")
    if not math.isfinite(args.start) or args.start < 0 or not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("Use a nonnegative --start and a positive --seconds.")
    if args.seed_time is not None and not args.start <= args.seed_time < args.start + args.seconds:
        parser.error("--seed-time must be inside the selected window.")
    if args.seed_frame is not None or args.seed_box is not None:
        if args.seed_frame is None or args.seed_frame < 0 or not args.seed_box or not args.text or args.seed_time is not None:
            parser.error("Use --seed-frame and --seed-box together with --text.")
        x1, y1, x2, y2 = args.seed_box
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            parser.error("--seed-box must be an ordered normalized XYXY box.")
    if args.stride < 1 or args.resolution < 1 or not 0 <= args.threshold <= 1:
        parser.error("Use positive --stride and --resolution and a --threshold between 0 and 1.")
    if args.text is not None and not args.text.strip():
        parser.error("--text cannot be empty.")
    if args.redetect_text is not None and not args.redetect_text.strip():
        parser.error("--redetect-text cannot be empty.")
    if args.point and not all(0 <= value <= 1 for value in args.point):
        parser.error("--point coordinates must be between 0 and 1.")
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment. Use your working VideoMind CUDA venv.")

    from muggled_sam.make_sam import make_sam_from_state_dict

    try:
        samples, fps = read_window(args.video, args.start, args.seconds, args.stride)
        seed = 0
        if args.seed_frame is not None:
            seed = next((i for i, sample in enumerate(samples) if sample.index == args.seed_frame), None)
            if seed is None:
                raise ValueError("The verified seed frame is outside the decoded window.")
        elif args.seed_time is not None:
            seed = min(range(len(samples)), key=lambda i: abs(samples[i].timestamp - args.seed_time))
        point = pick_point(samples[seed]) if args.pick_point else args.point
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
        print(f"Loading {args.checkpoint.name} on {torch.cuda.get_device_name()} ({dtype}).", flush=True)
        model = make_sam_from_state_dict(args.checkpoint).eval().to(device="cuda", dtype=dtype)
        run(args, samples, fps, model, point, seed)
    except torch.cuda.OutOfMemoryError as exc:
        parser.exit(1, f"CUDA ran out of memory. Rerun with --resolution 504 and a new output folder.\n{exc}\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"SAM 3.1 test failed: {exc}\n")


if __name__ == "__main__":
    main()
