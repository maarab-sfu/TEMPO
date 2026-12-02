"""Associate local SAM 3.1 tracklets across the windows of a sparse scan."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path, PureWindowsPath

import cv2
import numpy as np


OVERLAP_MIN = 0.55
APPEARANCE_MIN = 0.84
MATCH_MARGIN = 0.10


@dataclass
class Tracklet:
    candidate_id: str
    slot: int
    masks: dict
    color: np.ndarray
    aspect: float
    shift_frames: list


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def video_frames(capture, indices, size):
    previous = -2
    for index in indices:
        if 0 < index - previous <= 4 and previous >= 0:
            for _ in range(previous + 1, index):
                if not capture.grab():
                    raise OSError(f"Could not reach source frame {index}")
        elif not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
            raise OSError(f"Could not seek to source frame {index}")
        ok, image = capture.read()
        if not ok:
            raise OSError(f"Could not decode source frame {index}")
        previous = index
        if image.shape[1::-1] != size:
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        yield index, image


def load_masks(folder, row, size, count):
    with np.load(folder / row["mask_archive"], allow_pickle=False) as archive:
        masks = archive["masks"]
    if masks.dtype != np.bool_ or masks.shape != (count, size[1], size[0]):
        raise ValueError(f"Invalid mask archive: {row['mask_archive']}")
    return masks


def color_feature(hsv, mask):
    hist = cv2.calcHist([hsv], [0, 1, 2], mask.astype(np.uint8), [12, 4, 4],
                        [0, 180, 0, 256, 0, 256]).reshape(12, 4, 4)
    # Adjacent hue bins share a little mass to account for small lighting changes.
    hue = 0.8 * hist + 0.1 * np.roll(hist, 1, axis=0) + 0.1 * np.roll(hist, -1, axis=0)
    return np.sqrt(hue.ravel() / hue.sum())


def similarity(left, right):
    return float(np.clip(left @ right, 0, 1))


def summarize_tracklets(capture, folder, track):
    size = tuple(track["processed_size_wh"])
    frames = {row["frame_index"]: row for row in track["frames"]}
    ids = track["window"]["tracked_candidate_ids"]
    seed_index = track["window"]["seed_frame_index"]
    visible = [[] for _ in ids]
    for index, row in frames.items():
        for slot, item in enumerate(row["objects"]):
            if item["archive_index"] != slot or item["candidate_id"] != ids[slot]:
                raise ValueError(f"Unexpected track slot at source frame {index}")
            if item["mask_present"]:
                visible[slot].append(index)

    # Read a handful of clean frames per track for appearance. Use all visible
    # mask positions at low resolution to compare independently tracked overlaps.
    representatives = []
    for indices in visible:
        picked = {indices[i] for i in np.linspace(0, len(indices) - 1, min(5, len(indices))).round().astype(int)}
        if seed_index in indices:
            picked.add(seed_index)
        representatives.append(picked)
    requested = sorted(set().union(*representatives))
    colors = {i: cv2.cvtColor(img, cv2.COLOR_BGR2HSV) for i, img in video_frames(capture, requested, size)}
    features, geometry, aspects = ([{} for _ in ids], [{} for _ in ids], [[] for _ in ids])
    thumb_size = (128, 128)
    for index, row in frames.items():
        if not any(item["mask_present"] for item in row["objects"]):
            continue
        masks = load_masks(folder, row, size, len(ids))
        for slot, item in enumerate(row["objects"]):
            if not item["mask_present"]:
                continue
            small = cv2.resize(masks[slot].astype(np.float32), thumb_size,
                               interpolation=cv2.INTER_AREA) >= 0.20
            if small.any():
                geometry[slot][index] = np.packbits(small.ravel())
            if index in representatives[slot] and masks[slot].any():
                features[slot][index] = color_feature(colors[index], masks[slot])
                x1, y1, x2, y2 = item["bbox_xyxy"]
                aspects[slot].append(math.log((x2 - x1) / (y2 - y1)))

    output = []
    for slot, identifier in enumerate(ids):
        values = features[slot]
        if not values:
            continue
        reference = values.get(seed_index, next(iter(values.values())))
        # Keep seed appearance as the reference and flag abrupt changes for review.
        stable = [value for value in values.values() if similarity(reference, value) >= 0.70]
        combined = 0.65 * reference + 0.35 * np.mean(stable, axis=0)
        shifts = [index for index, value in values.items() if similarity(reference, value) < 0.55]
        output.append(Tracklet(identifier, slot, geometry[slot], combined / np.linalg.norm(combined),
                               float(np.median(aspects[slot])), shifts))
    return output


def compare(left, right):
    appearance = similarity(left.color, right.color)
    shape = math.exp(-abs(left.aspect - right.aspect))
    shared = left.masks.keys() & right.masks.keys()
    ious = []
    for index in shared:
        a, b = left.masks[index], right.masks[index]
        intersection = np.unpackbits(a & b).sum()
        union = np.unpackbits(a | b).sum()
        if union:
            ious.append(float(intersection / union))
    overlap = float(np.median(ious)) if ious else None
    if overlap is not None:
        if overlap < 0.15 and len(ious) >= 2:
            return {"status": "conflict", "score": 0.0, "overlap_iou": overlap,
                    "common_frames": len(ious), "appearance": appearance}
        supported = len(ious) >= 2 and overlap >= OVERLAP_MIN and sum(v >= OVERLAP_MIN for v in ious) >= 2
        status = "overlap_supported" if supported else "weak"
        score = (0.55 * overlap + 0.45 * appearance) if not supported else 0.92 + 0.08 * overlap
    else:
        visual_match = 0.9 * appearance + 0.1 * shape
        status = "appearance_tentative" if visual_match >= APPEARANCE_MIN else "weak"
        score = 0.90 * visual_match
    return {"status": status, "score": score, "overlap_iou": overlap,
            "common_frames": len(ious), "appearance": appearance}


def identity_candidates(tracklet, identities):
    results = []
    for global_id, history in identities.items():
        comparisons = [compare(tracklet, previous) for previous in history]
        if any(item["status"] == "conflict" for item in comparisons):
            continue
        # If any shared frame exists, use it to judge the link before relying on color alone.
        in_overlap = [item for item in comparisons if item["common_frames"]]
        best = max(in_overlap or comparisons, key=lambda item: item["score"])
        if best["score"] >= 0.65:
            results.append({"global_id": global_id, **best})
    return sorted(results, key=lambda item: -item["score"])


def assign_window(tracklets, identities):
    proposals = {item.candidate_id: identity_candidates(item, identities) for item in tracklets}
    reverse = defaultdict(list)
    for candidate_id, candidates in proposals.items():
        for candidate in candidates:
            reverse[candidate["global_id"]].append((candidate["score"], candidate_id))
    for values in reverse.values():
        values.sort(reverse=True)

    assignments = []
    for tracklet in tracklets:
        candidates = proposals[tracklet.candidate_id]
        best = candidates[0] if candidates else None
        link = False
        if best and best["status"] != "weak":
            competitors = reverse[best["global_id"]]
            margin = 0.025 if best["status"] == "overlap_supported" else MATCH_MARGIN
            clear_for_tracklet = len(candidates) == 1 or best["score"] - candidates[1]["score"] >= margin
            clear_for_identity = len(competitors) == 1 or best["score"] - competitors[1][0] >= margin
            link = (competitors[0][1] == tracklet.candidate_id and clear_for_tracklet and clear_for_identity)

        if link:
            global_id = best["global_id"]
            status = best["status"]
        else:
            global_id = f"G{len(identities) + 1}"
            status = "unresolved" if candidates else "first_sighting"
        identities.setdefault(global_id, []).append(tracklet)
        assignments.append({
            "candidate_id": tracklet.candidate_id, "local_slot": tracklet.slot,
            "global_id": global_id, "status": status,
            "match": best if link else None, "alternatives": candidates[:3],
            "possible_appearance_shift_frame_indices": tracklet.shift_frames,
        })
    return assignments


def render_overlays(capture, folder, manifest, assignments, output):
    size = tuple(manifest["processed_size_wh"])
    ids = manifest["window"]["tracked_candidate_ids"]
    by_slot = {row["local_slot"]: row for row in assignments}
    output.mkdir(parents=True)
    for row, (index, image) in zip(
        manifest["frames"], video_frames(capture, [row["frame_index"] for row in manifest["frames"]], size),
        strict=True,
    ):
        masks = load_masks(folder, row, size, len(ids))
        for slot, item in enumerate(row["objects"]):
            if not item["mask_present"] or slot not in by_slot:
                continue
            assignment = by_slot[slot]
            identifier = assignment["global_id"]
            hue = int(identifier[1:]) * 67 % 180
            color = tuple(int(v) for v in cv2.cvtColor(np.array([[[hue, 210, 255]]], dtype=np.uint8),
                                                      cv2.COLOR_HSV2BGR)[0, 0])
            mask = masks[slot]
            image[mask] = image[mask] * 0.55 + np.array(color) * 0.45
            x1, y1, x2, y2 = item["bbox_xyxy"]
            cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), color, 1)
            uncertain = assignment["status"] in {"unresolved", "appearance_tentative"}
            label = f"{identifier}{'?' if uncertain else ''} / C{slot + 1}"
            cv2.putText(image, label, (x1, max(17, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        cv2.putText(image, f"{row['timestamp']:.3f}s", (7, 19), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 2)
        ok, encoded = cv2.imencode(".jpg", image)
        if not ok:
            raise OSError(f"Could not encode overlay for source frame {index}")
        encoded.tofile(output / f"{index:08d}.jpg")


def run(args):
    data = read_json(args.candidates)
    root = args.candidates.parent
    windows = sorted((w for w in data["windows"] if w["status"] == "tracked"),
                     key=lambda row: row["seed_frame_index"])
    if not windows:
        raise ValueError("No tracked windows found in the candidate manifest.")
    video = args.video or Path(data["source_video"])
    if not video.is_file() or video.name.casefold() != PureWindowsPath(data["source_video"]).name.casefold():
        raise ValueError("Provide the original source video with --video if its location changed.")
    paths = [root / window["track_manifest"] for window in windows]
    for path in paths:
        if not path.is_file():
            raise ValueError(f"Missing {path}. Use candidates.json in the full sparse-scan output directory.")

    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isclose(fps, data["source_fps"], abs_tol=0.05):
            raise ValueError("The source video could not be opened or its FPS differs from the scan.")
        args.output.mkdir(parents=True)
        identities, reports = {}, []
        for window, path in zip(windows, paths, strict=True):
            manifest = read_json(path)
            tracks = summarize_tracklets(cap, path.parent, manifest)
            assignments = assign_window(tracks, identities)
            overlay_path = Path("overlays") / window["window_id"]
            render_overlays(cap, path.parent, manifest, assignments, args.output / overlay_path)
            reports.append({
                "window_id": window["window_id"], "seed_timestamp": window["seed_timestamp"],
                "source_track_manifest": str(path.resolve()),
                "overlay_dir": overlay_path.as_posix(), "assignments": assignments,
            })
            print(f"{window['window_id']}: " + ", ".join(
                f"C{row['local_slot'] + 1} -> {row['global_id']} ({row['status']})"
                for row in assignments
            ), flush=True)
        report = {
            "schema_version": 1, "source_video": str(video.resolve()),
            "source_candidates": str(args.candidates.resolve()),
            "identity_count": len(identities), "windows": reports,
        }
        (args.output / "identities.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", type=Path, help="Original video, if it has moved.")
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Identity linking failed: {exc}\n")


if __name__ == "__main__":
    main()
