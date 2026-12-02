"""Generate question-independent SAM 2 mask proposals on video keyframes."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


COLORS = (
    (35, 180, 255), (80, 220, 80), (255, 110, 70),
    (225, 90, 220), (70, 225, 240), (255, 210, 80),
)


def sample_frames(video, interval, max_side):
    import cv2

    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {video}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        next_sample = 0.0
        previous = -1.0
        frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            source_time = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            time_source = "decoder"
            if not math.isfinite(source_time) or source_time < 0 or source_time <= previous:
                if not math.isfinite(fps) or fps <= 0:
                    raise ValueError("Video decoder supplied neither usable timestamps nor FPS")
                source_time = max(frame_index / fps, previous + 1 / fps)
                time_source = "fps_fallback"
            previous = source_time

            if source_time + 1e-8 >= next_sample:
                next_sample = (math.floor((source_time + 1e-8) / interval) + 1) * interval
                height, width = frame.shape[:2]
                scale = min(1.0, max_side / max(height, width))
                if scale < 1.0:
                    frame = cv2.resize(
                        frame,
                        (max(1, round(width * scale)), max(1, round(height * scale))),
                        interpolation=cv2.INTER_AREA,
                    )
                yield frame_index, source_time, time_source, (width, height), frame
            frame_index += 1
    finally:
        capture.release()


def summarize_masks(result, shape):
    masks = []
    rows = []
    for raw_mask, raw_score in zip(result["masks"], result["scores"], strict=True):
        if hasattr(raw_mask, "detach"):
            raw_mask = raw_mask.detach().cpu().numpy()
        mask = np.asarray(raw_mask, dtype=bool)
        if mask.shape != shape:
            raise ValueError(f"Mask shape {mask.shape} does not match keyframe shape {shape}")
        ys, xs = np.nonzero(mask)
        if not len(xs):
            continue
        rows.append({
            "proposal_index": len(masks),
            "predicted_iou": round(float(raw_score), 6),
            "bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
            "mask_pixels": int(len(xs)),
        })
        masks.append(mask)
    return rows, np.stack(masks) if masks else np.empty((0, *shape), dtype=bool)


def render_overlay(frame, rows, masks):
    import cv2

    overlay = frame.copy()
    # Draw smaller regions last so they remain visible inside larger proposals.
    for row in sorted(rows, key=lambda item: -item["mask_pixels"]):
        index = row["proposal_index"]
        color = COLORS[index % len(COLORS)]
        mask = masks[index]
        overlay[mask] = frame[mask] * 0.55 + np.asarray(color) * 0.45
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, contours, -1, color, 1)
    return overlay


def index_video(args, generator):
    import cv2
    from PIL import Image

    output = args.output.resolve()
    try:
        output.mkdir(parents=True)
    except FileExistsError as exc:
        raise ValueError(f"Output already exists. Choose a new directory: {output}") from exc
    for name in ("frames", "overlays", "masks"):
        (output / name).mkdir()

    keyframes = []
    with (output / "proposals.progress.jsonl").open("x", encoding="utf-8") as progress:
        for index, timestamp, time_source, source_size, frame in sample_frames(
            args.video, args.interval, args.max_side
        ):
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = generator(
                image, points_per_batch=args.points_per_batch, pred_iou_thresh=args.pred_iou
            )
            rows, masks = summarize_masks(result, frame.shape[:2])
            frame_path = f"frames/{index:08d}.png"
            overlay_path = f"overlays/{index:08d}.jpg"
            mask_path = f"masks/{index:08d}.npz"
            if not cv2.imwrite(str(output / frame_path), frame):
                raise OSError(f"Could not write {frame_path}")
            if not cv2.imwrite(str(output / overlay_path), render_overlay(frame, rows, masks)):
                raise OSError(f"Could not write {overlay_path}")
            np.savez_compressed(output / mask_path, masks=masks)
            keyframe = {
                "frame_index": index,
                "timestamp": round(timestamp, 6),
                "timestamp_source": time_source,
                "source_size_wh": source_size,
                "processed_size_wh": [frame.shape[1], frame.shape[0]],
                "frame": frame_path,
                "overlay": overlay_path,
                "mask_archive": mask_path,
                "proposals": rows,
            }
            progress.write(json.dumps(keyframe, allow_nan=False) + "\n")
            progress.flush()
            keyframes.append(keyframe)
            print(f"{timestamp:7.2f}s  frame {index:6d}  {len(rows):3d} masks", flush=True)

    if not keyframes:
        raise ValueError(f"No decodable frames in {args.video}")
    manifest = {
        "schema_version": 1,
        "video": str(args.video.resolve()),
        "model": args.model,
        "sampling_interval": args.interval,
        "max_side": args.max_side,
        "predicted_iou_threshold": args.pred_iou,
        "keyframes": keyframes,
    }
    (output / "proposals.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Saved {len(keyframes)} keyframes to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--max-side", type=int, default=960)
    parser.add_argument("--model", default="facebook/sam2.1-hiera-tiny")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--points-per-batch", type=int, default=16)
    parser.add_argument("--pred-iou", type=float, default=0.8)
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"Video not found: {args.video}")
    if args.output.exists():
        parser.error(f"Output already exists. Choose a new directory: {args.output}")
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be finite and positive")
    if min(args.max_side, args.points_per_batch) < 1 or not 0 <= args.pred_iou <= 1:
        parser.error("Use positive sizes and a --pred-iou threshold between 0 and 1")

    from transformers import pipeline

    generator = pipeline("mask-generation", model=args.model, device=args.device)
    index_video(args, generator)


if __name__ == "__main__":
    main()
