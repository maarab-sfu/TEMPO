"""Find SAM 3.1 candidates across a video and track them in short windows."""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torch.nn.functional import interpolate

if __package__:
    from .track_scene_sam31 import mask_appearance, write_image
else:
    from track_scene_sam31 import mask_appearance, write_image


COLORS = ((60, 210, 255), (255, 165, 70), (110, 235, 110), (235, 120, 240),
          (200, 230, 65), (95, 120, 255))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def resize_frame(image, max_side):
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale == 1.0:
        return image
    return cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                      interpolation=cv2.INTER_AREA)


def timestamp(capture, index, fps):
    value = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
    if math.isfinite(value) and (value > 0 or index == 0 and value == 0):
        return round(value, 6), "decoder"
    return round(index / fps, 6), "fps_estimate"


def seek(capture, index):
    if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
        raise OSError(f"Could not seek to source frame {index}")


def mask_box(mask):
    ys, xs = np.where(mask)
    if not len(xs):
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def mask_pixels(logits, image):
    return (interpolate(logits.float(), size=image.shape[:2], mode="bilinear",
                        align_corners=False)[:, 0] > 0).cpu().numpy()


def annotate(image, masks, labels, seconds):
    overlay = image.copy()
    boxes = [mask_box(mask) for mask in masks]
    for index, (mask, box, label) in enumerate(zip(masks, boxes, labels, strict=True)):
        if box is None:
            continue
        color = COLORS[index % len(COLORS)]
        overlay[mask] = overlay[mask] * 0.55 + np.array(color) * 0.45
        x1, y1, x2, y2 = box
        cv2.rectangle(overlay, (x1, y1), (x2 - 1, y2 - 1), color, 1)
        cv2.putText(overlay, label, (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, color, 2, cv2.LINE_AA)
    cv2.putText(overlay, f"{seconds:.3f}s", (7, 19), cv2.FONT_HERSHEY_SIMPLEX,
                0.50, (255, 255, 255), 2, cv2.LINE_AA)
    return overlay, boxes


def detect_candidates(detector, image, args):
    encoded = detector.encode_image(image, args.resolution)
    prompt = detector.encode_exemplars(encoded, text=args.text)
    raw_masks, _, scores, _ = detector.generate_detections(
        encoded, prompt, detection_filter_threshold=args.threshold,
    )
    if scores.numel() == 0:
        return np.zeros((0, *image.shape[:2]), dtype=bool), None, []
    order = scores[0].argsort(descending=True)
    logits = raw_masks[0, order].unsqueeze(1)
    ranked_scores = scores[0, order].float().cpu().tolist()
    native_masks = (logits[:, 0] > 0).cpu().numpy()
    # Suppress only near-duplicate masks in this frame. IDs across frames are independent.
    retained = []
    for index, mask in enumerate(native_masks):
        if not mask.any() or not math.isfinite(ranked_scores[index]):
            continue
        if all(np.count_nonzero(mask & native_masks[other]) / np.count_nonzero(mask | native_masks[other]) < 0.8
               for other in retained):
            retained.append(index)
    if not retained:
        return np.zeros((0, *image.shape[:2]), dtype=bool), None, []
    kept_logits = logits[retained].float().cpu()
    masks = mask_pixels(kept_logits, image)
    valid = masks.reshape(len(retained), -1).any(axis=1)
    return (masks[valid], kept_logits.numpy()[valid].astype(np.float16) if valid.any() else None,
            [ranked_scores[i] for i, keep in zip(retained, valid, strict=True) if keep])


def corroborate_seed(capture, index, fps, image, mask, box, detector, args, stop):
    """Look for a nearby text detection consistent with the anchor mask."""
    x1, y1, x2, y2 = box
    center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
    area = (x2 - x1) * (y2 - y1)
    allowed_motion = max(math.hypot(x2 - x1, y2 - y1), 0.08 * math.hypot(*image.shape[:2]))
    appearance = mask_appearance(image, mask)
    offset = max(1, round(min(0.2, args.window_seconds / 4) * fps))
    probes = []
    for probe_index in (index - offset, index + offset):
        if not 0 <= probe_index < stop:
            continue
        probe = {"frame_index": probe_index, "status": "decode_error"}
        probes.append(probe)
        try:
            seek(capture, probe_index)
            ok, frame = capture.read()
        except OSError:
            continue
        if not ok:
            continue
        frame = resize_frame(frame, args.max_image_side)
        masks, _, scores = detect_candidates(detector, frame, args)
        probe["status"] = "no_match"
        for candidate, score in zip(masks, scores, strict=True):
            a, b, c, d = mask_box(candidate)
            ratio = (c - a) * (d - b) / area
            movement = math.hypot((a + c) / 2 - center_x, (b + d) / 2 - center_y)
            if not 0.25 <= ratio <= 4 or movement > allowed_motion:
                continue
            similarity = float(appearance @ mask_appearance(frame, candidate))
            if similarity >= 0.70:
                probe.update(status="matched", appearance_similarity=round(similarity, 6),
                             detection_score=round(score, 6))
                return {"status": "confirmed", "probes": probes}
    return {"status": "unconfirmed", "probes": probes}


def scan(capture, fps, indices, detector, args, stop):
    samples = []
    with (args.output / "scan_progress.jsonl").open("x", encoding="utf-8") as progress:
        for number, index in enumerate(indices, start=1):
            row = {"frame_index": index, "timestamp": round(index / fps, 6),
                   "timestamp_source": "fps_estimate", "status": "decode_error", "candidates": []}
            try:
                seek(capture, index)
                ok, image = capture.read()
                if not ok:
                    raise OSError(f"Could not decode source frame {index}")
            except OSError as exc:
                row["error"] = str(exc)
            else:
                seconds, time_source = timestamp(capture, index, fps)
                image = resize_frame(image, args.max_image_side)
                masks, logits, scores = detect_candidates(detector, image, args)
                ids = [f"f{index:08d}-c{i:02d}" for i in range(1, len(scores) + 1)]
                overlay_path = None
                seed_path = None
                if args.metadata_only:
                    boxes = [mask_box(mask) for mask in masks]
                else:
                    overlay, boxes = annotate(image, masks, [f"C{i}" for i in range(1, len(ids) + 1)], seconds)
                    overlay_path = f"scan_overlays/{index:08d}.jpg"
                    write_image(args.output / overlay_path, overlay)
                    if logits is not None:
                        seed_path = f"seeds/{index:08d}.npz"
                        np.savez_compressed(args.output / seed_path, logits=logits, masks=masks)
                row = {
                    "frame_index": index, "timestamp": seconds, "timestamp_source": time_source,
                    "status": "scanned", "processed_size_wh": [image.shape[1], image.shape[0]],
                    "overlay": overlay_path, "seed_archive": seed_path,
                    "candidates": [
                        {"candidate_id": identifier, "archive_index": slot,
                         "bbox_xyxy": box, "detection_score": round(score, 6)}
                        for slot, (identifier, box, score) in enumerate(zip(ids, boxes, scores, strict=True))
                    ],
                }
                if args.validate_seeds and row["candidates"]:
                    if scores[0] < args.seed_min_score:
                        row["seed_validation"] = {"status": "below_seed_score", "probes": []}
                    else:
                        row["seed_validation"] = corroborate_seed(
                            capture, index, fps, image, masks[0], boxes[0], detector, args, stop,
                        )
            samples.append(row)
            progress.write(json.dumps(row, allow_nan=False) + "\n")
            progress.flush()
            if number % 25 == 0 or len(indices) <= 40 or number == len(indices):
                print(f"Scan {number}/{len(indices)}  {row['timestamp']:8.2f}s  "
                      f"{len(row['candidates'])} candidates  {row['status']}", flush=True)
    return samples


def plan_windows(samples, first, stop, fps, args):
    hits = [row for row in samples if row["candidates"]]
    count = min(args.max_track_windows, len(hits))
    chosen = set(np.linspace(0, len(hits) - 1, count).round().astype(int)) if count else set()
    radius = round(args.window_seconds * fps / 2)
    windows = []
    for number, sample in enumerate(hits):
        anchor = sample["frame_index"]
        start = max(first, anchor - radius)
        # Align the tracking grid to the seed frame even with stride > 1.
        start = anchor - (anchor - start) // args.track_stride * args.track_stride
        selected = number in chosen
        windows.append({
            "window_id": f"w{anchor:08d}", "seed_frame_index": anchor,
            "seed_timestamp": sample["timestamp"], "first_frame_index": start,
            "stop_frame_exclusive": min(stop, anchor + radius + 1),
            "status": "planned" if selected else "not_scheduled",
            "seed_archive": sample["seed_archive"],
            "candidate_ids": [row["candidate_id"] for row in sample["candidates"]],
            "tracked_candidate_ids": [row["candidate_id"] for row in sample["candidates"][:args.max_track_objects]]
                                     if selected else [],
        })
    return windows


def read_window(capture, window, fps, args):
    start, stop = window["first_frame_index"], window["stop_frame_exclusive"]
    seek(capture, start)
    frames = {}
    for index in range(start, stop):
        if (index - start) % args.track_stride:
            if not capture.grab():
                break
            continue
        ok, image = capture.read()
        if not ok:
            break
        seconds, time_source = timestamp(capture, index, fps)
        frames[index] = (seconds, time_source, resize_frame(image, args.max_image_side))
    return frames


def save_tracking_frame(folder, index, sample, masks, present, ids, phase, scores):
    seconds, time_source, image = sample
    name = f"{index:08d}"
    overlay_name, mask_name = f"overlays/{name}.jpg", f"masks/{name}.npz"
    overlay, boxes = annotate(image, masks, [f"C{i}" for i in range(1, len(ids) + 1)], seconds)
    write_image(folder / overlay_name, overlay)
    np.savez_compressed(folder / mask_name, masks=masks)
    return {
        "frame_index": index, "timestamp": seconds, "timestamp_source": time_source,
        "phase": phase, "overlay": overlay_name, "mask_archive": mask_name,
        "objects": [
            {"candidate_id": identifier, "archive_index": slot, "mask_present": bool(valid and box),
             "bbox_xyxy": box, "presence_logit": score}
            for slot, (identifier, valid, box, score) in enumerate(zip(ids, present, boxes, scores, strict=True))
        ],
    }


def track_window(capture, fps, window, tracker, args, device, dtype):
    frames = read_window(capture, window, fps, args)
    anchor = window["seed_frame_index"]
    if anchor not in frames:
        raise OSError(f"Could not decode tracking seed source frame {anchor}")
    ids = window["tracked_candidate_ids"]
    with np.load(args.output / window["seed_archive"], allow_pickle=False) as seed:
        logits = torch.from_numpy(seed["logits"][:len(ids)]).to(device=device, dtype=dtype)
    seed_image = frames[anchor][2]
    seed_encoding = tracker.encode_image(seed_image, args.resolution)
    memory = tracker.encode_prompt_memory_from_mask(seed_encoding, logits)
    seed_masks = mask_pixels(logits, seed_image)
    del seed_encoding, logits

    folder = args.output / "tracking" / window["window_id"]
    (folder / "overlays").mkdir(parents=True)
    (folder / "masks").mkdir()
    rows = {anchor: save_tracking_frame(folder, anchor, frames[anchor], seed_masks,
                                        [True] * len(ids), ids, "seed", [None] * len(ids))}
    for direction, indices in (
        ("forward", sorted(i for i in frames if i > anchor)),
        ("backward", sorted((i for i in frames if i < anchor), reverse=True)),
    ):
        recent = deque(maxlen=6)
        for index in indices:
            sample = frames[index]
            encoded = tracker.encode_image(sample[2], args.resolution)
            masks, _, pointers, presence = tracker.step_video_masking_multiplex(
                encoded, [memory], recent, num_multiplex_objects=len(ids),
            )
            valid = (presence.reshape(-1) > 0)
            binary = mask_pixels(masks, sample[2])
            present = valid.cpu().numpy()
            binary[~present] = False
            if binary.any():
                recent.append(tracker.encode_frame_memory(encoded, masks, pointers, presence))
            scores = [v if math.isfinite(v) else None for v in presence.reshape(-1).float().cpu().tolist()]
            rows[index] = save_tracking_frame(folder, index, sample, binary, present, ids, direction, scores)

    path = folder / "tracks.json"
    write_json(path, {"source_video": str(args.video), "source_fps": fps, "window": window,
                      "processed_size_wh": [seed_image.shape[1], seed_image.shape[0]],
                      "frames": [rows[i] for i in sorted(rows)]})
    return path.relative_to(args.output).as_posix()


@torch.inference_mode()
def run(args, core, device, dtype):
    started = perf_counter()
    capture = cv2.VideoCapture(str(args.video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not capture.isOpened() or not all(math.isfinite(x) and x > 0 for x in (fps, frame_count)):
            raise ValueError("Could not open the video or read its frame rate and frame count.")
        first = round(args.start * fps)
        stop = round(frame_count)
        if args.seconds is not None:
            stop = min(stop, first + max(1, round(args.seconds * fps)))
        if first >= stop:
            raise ValueError("The requested scan starts after the end of the video.")
        stride = max(1.0, args.sample_seconds * fps)
        indices = [first + round(i * stride) for i in range(math.ceil((stop - first) / stride))
                   if first + round(i * stride) < stop]
        args.output.mkdir(parents=True)
        if not args.metadata_only:
            (args.output / "scan_overlays").mkdir()
            (args.output / "seeds").mkdir()
        samples = scan(capture, fps, indices, core.get_detector_context(), args, stop)
        windows = plan_windows(samples, first, stop, fps, args)
        result = {
            "schema_version": 1, "source_video": str(args.video), "source_fps": fps,
            "object_phrase": args.text, "checkpoint": args.checkpoint.name,
            "requested_scan_interval_seconds": args.sample_seconds,
            "nominal_source_frame_step": stride, "detection_threshold": args.threshold,
            "resolution": args.resolution, "tracking_stride": args.track_stride,
            "scan_seconds_elapsed": round(perf_counter() - started, 3),
            "sample_count": len(samples), "candidate_count": sum(len(row["candidates"]) for row in samples),
            "samples": samples, "windows": windows,
        }
        manifest = args.output / "candidates.json"
        write_json(manifest, result)
        tracker = core.get_tracking_context() if args.max_track_windows else None
        for window in windows:
            if window["status"] != "planned":
                continue
            print(f"Track {window['window_id']} at {window['seed_timestamp']:.2f}s: "
                  f"{len(window['tracked_candidate_ids'])} candidates", flush=True)
            try:
                window["track_manifest"] = track_window(capture, fps, window, tracker, args, device, dtype)
                window["status"] = "tracked"
            except (OSError, torch.cuda.OutOfMemoryError) as exc:
                window.update(status="tracking_error", error=str(exc))
                print(f"  {window['status']}: {exc}", flush=True)
            write_json(manifest, result)

        result["total_seconds_elapsed"] = round(perf_counter() - started, 3)
        write_json(manifest, result)
        print(f"{len(samples)} samples, {result['candidate_count']} candidates, "
              f"{sum(window['status'] == 'tracked' for window in windows)} tracked windows.")
        print(f"Review: {manifest}")
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--text", required=True, help='Broad concept, e.g. "toy car".')
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/sam3.1_multiplex.pt"))
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--seconds", type=float, help="Optional scan duration. Defaults to the end of the video.")
    parser.add_argument("--sample-seconds", type=float, default=2)
    parser.add_argument("--window-seconds", type=float, default=3)
    parser.add_argument("--max-track-windows", type=int, default=4, help="Track 0 to run the scan only.")
    parser.add_argument("--metadata-only", action="store_true",
                        help="Skip scan images and mask archives when --max-track-windows is 0.")
    parser.add_argument("--validate-seeds", action="store_true",
                        help="Corroborate the leading detection in nearby frames in metadata-only mode.")
    parser.add_argument("--seed-min-score", type=float, help="Minimum anchor score before corroboration.")
    parser.add_argument("--max-track-objects", type=int, default=8, help="Maximum tracks per selected window (1–16).")
    parser.add_argument("--track-stride", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--resolution", type=int, default=1008)
    parser.add_argument("--max-image-side", type=int, default=1024)
    args = parser.parse_args()
    args.video, args.checkpoint, args.output = (path.resolve() for path in (args.video, args.checkpoint, args.output))
    args.text = args.text.strip()
    if not args.video.is_file() or not args.checkpoint.is_file() or args.output.exists() or not args.text:
        parser.error("Provide a video, a SAM 3.1 checkpoint, a search phrase, and a new output directory.")
    positive_times = [args.sample_seconds, args.window_seconds]
    if args.seconds is not None:
        positive_times.append(args.seconds)
    if not math.isfinite(args.start) or args.start < 0 or not all(math.isfinite(x) and x > 0 for x in positive_times):
        parser.error("Use finite positive durations and a nonnegative start.")
    if (args.max_track_windows < 0 or not 1 <= args.max_track_objects <= 16
            or min(args.track_stride, args.resolution, args.max_image_side) < 1
            or not 0 <= args.threshold <= 1):
        parser.error("Invalid tracking budget, resolution, or threshold.")
    if args.metadata_only and args.max_track_windows:
        parser.error("--metadata-only requires --max-track-windows 0.")
    if args.validate_seeds and not args.metadata_only:
        parser.error("--validate-seeds requires --metadata-only.")
    if args.seed_min_score is None:
        args.seed_min_score = args.threshold
    elif not args.threshold <= args.seed_min_score <= 1:
        parser.error("--seed-min-score must be at least --threshold and at most 1.")
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Run this in your existing VideoMind CUDA virtual environment.")

    from muggled_sam.make_sam import make_sam_from_state_dict

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    try:
        model = make_sam_from_state_dict(args.checkpoint).eval().to(device="cuda", dtype=dtype)
        if not hasattr(model.get_tracking_context(), "step_video_masking_multiplex"):
            raise ValueError("Use SAM 3.1 multiplex weights.")
        run(args, model, "cuda", dtype)
    except (OSError, ValueError, torch.cuda.OutOfMemoryError) as exc:
        parser.exit(1, f"Sparse scan failed: {exc}\n")


if __name__ == "__main__":
    main()
