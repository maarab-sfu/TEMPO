"""Link VideoMind scene proposals into tracks without rerunning SAM 2."""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Proposal:
    index: int
    box: tuple[int, int, int, int]
    mask: np.ndarray  # Cropped to box; right and bottom are exclusive.
    area: int
    center: np.ndarray
    appearance: np.ndarray
    predicted_iou: float


@dataclass
class Track:
    id: int
    last: Proposal
    last_position: int
    last_timestamp: float
    velocity: np.ndarray | None = None


def load_keyframe(root, row):
    frame_path = root / row["frame"]
    frame = cv2.imdecode(np.fromfile(frame_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Could not decode {frame_path}")
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    with np.load(root / row["mask_archive"], allow_pickle=False) as archive:
        masks = archive["masks"]
    if masks.shape != (len(row["proposals"]), height, width) or masks.dtype != np.bool_:
        raise ValueError(f"Unexpected mask archive for frame {row['frame_index']}")

    proposals = {}
    for item in row["proposals"]:
        index = item["proposal_index"]
        x1, y1, x2, y2 = item["bbox_xyxy"]
        if not (0 <= index < len(masks) and index not in proposals
                and 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Invalid proposal {index} on frame {row['frame_index']}")
        mask = masks[index, y1:y2, x1:x2].copy()
        area = int(mask.sum())
        if area == 0 or area != item["mask_pixels"]:
            raise ValueError(f"Mask area mismatch on frame {row['frame_index']}, proposal {index}")
        hsv_crop = hsv[y1:y2, x1:x2]
        hist = cv2.calcHist(
            [hsv_crop], [0, 1, 2], mask.astype(np.uint8), [12, 4, 4],
            [0, 180, 0, 256, 0, 256],
        ).ravel()
        ys, xs = np.nonzero(mask)
        proposals[index] = Proposal(
            index, (x1, y1, x2, y2), mask, area,
            np.array([x1 + xs.mean(), y1 + ys.mean()]),
            np.sqrt(hist / area), float(item["predicted_iou"]),
        )
    return frame, proposals


def optical_displacement(previous, current, proposal):
    x1, y1, x2, y2 = proposal.box
    corners = cv2.goodFeaturesToTrack(
        previous[y1:y2, x1:x2], 30, 0.01, 3, mask=proposal.mask.astype(np.uint8)
    )
    if corners is None or len(corners) < 3:
        return None
    corners += np.array([x1, y1], dtype=np.float32)
    forward, ok_forward, _ = cv2.calcOpticalFlowPyrLK(previous, current, corners, None)
    if forward is None or ok_forward is None:
        return None
    forward_ok = ok_forward.ravel().astype(bool) & np.isfinite(forward).all(axis=(1, 2))
    original, forward = corners[forward_ok], forward[forward_ok]
    if len(forward) < 3:
        return None
    backward, ok_backward, _ = cv2.calcOpticalFlowPyrLK(current, previous, forward, None)
    if backward is None or ok_backward is None:
        return None
    consistent = (
        ok_backward.ravel().astype(bool)
        & (np.linalg.norm((backward - original)[:, 0], axis=1) <= 1.5)
    )
    if np.count_nonzero(consistent) < 3:
        return None
    vectors = (forward - original)[consistent, 0]
    displacement = np.median(vectors, axis=0)
    coherent = np.linalg.norm(vectors - displacement, axis=1) <= 3.0
    if np.count_nonzero(coherent) < max(3, math.ceil(len(corners) * 0.4)):
        return None
    return np.median(vectors[coherent], axis=0)


def mask_intersection(old, new, displacement):
    dx, dy = np.rint(displacement).astype(int)
    ax, ay, ar, ab = old.box
    bx, by, br, bb = new.box
    ax, ay, ar, ab = ax + dx, ay + dy, ar + dx, ab + dy
    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ar, br), min(ab, bb)
    if right <= left or bottom <= top:
        return 0
    old_crop = old.mask[top - ay:bottom - ay, left - ax:right - ax]
    new_crop = new.mask[top - by:bottom - by, left - bx:right - bx]
    return int(np.count_nonzero(old_crop & new_crop))


def candidate_match(track, new, displacement, motion_source, missed, frame_diagonal):
    old = track.last
    area_ratio = min(old.area, new.area) / max(old.area, new.area)
    distance = float(np.linalg.norm(old.center + displacement - new.center))
    extent = max(math.sqrt(old.area), math.sqrt(new.area))
    reach = max(10, min(0.12 * frame_diagonal, 0.75 * extent + 6))
    if area_ratio < 0.18 or distance > reach * (1.4 if missed else 1.0):
        return None

    appearance = min(1.0, float(old.appearance @ new.appearance))
    if appearance < 0.45:
        return None
    intersection = mask_intersection(old, new, displacement)
    iou = intersection / (old.area + new.area - intersection)
    containment = intersection / min(old.area, new.area)
    # Containment gives partial masks a chance, with an appearance and size check.
    overlap = max(iou, 0.7 * containment * math.sqrt(area_ratio))
    proximity = math.exp(-0.5 * (distance / (reach * 0.5)) ** 2)
    score = 0.38 * overlap + 0.29 * appearance + 0.23 * proximity + 0.10 * area_ratio
    score -= 0.04 * missed
    return {
        "track_id": track.id,
        "proposal_index": new.index,
        "score": score,
        "warped_mask_iou": iou,
        "containment": containment,
        "appearance_similarity": appearance,
        "center_error_px": distance,
        "area_ratio": area_ratio,
        "motion_source": motion_source,
        "predicted_displacement_xy": [float(value) for value in displacement],
        "missed_keyframes": missed,
    }


def can_link(candidate, for_track, for_proposal):
    missed = candidate["missed_keyframes"]
    score = candidate["score"]
    if missed:
        if score < 0.73 or candidate["appearance_similarity"] < 0.8:
            return False
    elif score < 0.60:
        return False
    if candidate["warped_mask_iou"] == 0 and candidate["appearance_similarity"] < 0.80:
        return False

    margin = 0.10 if missed else 0.07
    for ranking in (for_track, for_proposal):
        if ranking[0] is not candidate:
            return False
        if len(ranking) > 1 and score - ranking[1]["score"] < margin:
            return False
    return True


def match_frame(active, proposals, position, timestamp, previous, current):
    by_track = {track.id: [] for track in active}
    by_proposal = {index: [] for index in proposals}
    if not proposals:
        return {}, by_proposal
    diagonal = math.hypot(*current.shape)
    for track in active:
        missed = position - track.last_position - 1
        displacement = None
        if missed == 0 and previous is not None and previous.shape == current.shape:
            displacement = optical_displacement(previous, current, track.last)
        motion_source = "optical_flow"
        if displacement is None:
            if track.velocity is not None:
                displacement = track.velocity * (timestamp - track.last_timestamp)
                motion_source = "previous_velocity"
            else:
                displacement = np.zeros(2)
                motion_source = "stationary"

        for index, proposal in proposals.items():
            candidate = candidate_match(track, proposal, displacement, motion_source, missed, diagonal)
            if candidate is not None and candidate["score"] >= 0.45:
                by_proposal[index].append(candidate)
                by_track[track.id].append(candidate)

    for ranking in (*by_track.values(), *by_proposal.values()):
        ranking.sort(key=lambda candidate: -candidate["score"])
    links = {}
    for index, ranking in by_proposal.items():
        if ranking and can_link(ranking[0], by_track[ranking[0]["track_id"]], ranking):
            links[index] = ranking[0]
    return links, by_proposal


def draw_tracks(frame, proposals, observations):
    overlay = frame.copy()
    positions = []
    ordered = sorted(observations, key=lambda row: -proposals[row["proposal_index"]].area)
    for item in ordered:
        proposal = proposals[item["proposal_index"]]
        x1, y1, x2, y2 = proposal.box
        track_id = item["track_id"]
        hue = (track_id * 67) % 180
        hsv = np.array([[[hue, 200, 255]]], dtype=np.uint8)
        color = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
        crop = overlay[y1:y2, x1:x2]
        crop[proposal.mask] = crop[proposal.mask] * 0.55 + color * 0.45
        x, y = np.rint(proposal.center).astype(int)
        label = f"T{track_id}"
        if item["status"] in {"ambiguous_start", "linked_after_gap"}:
            label += "?"
        positions.append((label, (int(x), int(y))))
    for label, position in positions:
        cv2.putText(overlay, label, position, cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(overlay, label, position, cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return overlay


def link_scene(manifest_path, output, max_missed):
    source = json.loads(manifest_path.read_text(encoding="utf-8"))
    if source.get("schema_version") != 1 or not source.get("keyframes"):
        raise ValueError("Expected a completed Step 1 proposals.json with keyframes")
    keyframes = source["keyframes"]
    for before, after in zip(keyframes, keyframes[1:]):
        if (after["frame_index"] <= before["frame_index"]
                or after["timestamp"] <= before["timestamp"]):
            raise ValueError("Input keyframes must be ordered by frame index and timestamp")

    output.mkdir(parents=True)
    (output / "overlays").mkdir()
    tracks, active, frame_rows = {}, {}, []
    previous = None
    for position, row in enumerate(keyframes):
        frame, proposals = load_keyframe(manifest_path.parent, row)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        timestamp = row["timestamp"]
        active = {i: track for i, track in active.items()
                  if position - track.last_position - 1 <= max_missed}
        links, candidates = match_frame(active.values(), proposals, position, timestamp, previous, gray)
        observations = []
        for index, proposal in proposals.items():
            candidate = links.get(index)
            alternatives = []
            gap = []
            if candidate is None:
                track = Track(len(tracks) + 1, proposal, position, timestamp)
                active[track.id] = track
                tracks[track.id] = []
                alternatives = candidates[index][:3]
                status = "ambiguous_start" if alternatives else "new"
            else:
                track = active[candidate["track_id"]]
                gap = [item["frame_index"] for item in keyframes[track.last_position + 1:position]]
                status = "linked_after_gap" if gap else "linked"
                track.velocity = (proposal.center - track.last.center) / (timestamp - track.last_timestamp)
                track.last, track.last_position, track.last_timestamp = proposal, position, timestamp

            observation = {
                "track_id": track.id,
                "frame_index": row["frame_index"],
                "timestamp": timestamp,
                "proposal_index": index,
                "bbox_xyxy": proposal.box,
                "predicted_iou": proposal.predicted_iou,
                "status": status,
                "association": candidate,
                "candidate_links": alternatives,
                "gap_frame_indices": gap,
            }
            observations.append(observation)
            tracks[track.id].append(observation)

        overlay = f"overlays/{row['frame_index']:08d}.jpg"
        ok, encoded = cv2.imencode(".jpg", draw_tracks(frame, proposals, observations))
        if not ok:
            raise OSError(f"Could not encode {overlay}")
        encoded.tofile(output / overlay)
        frame_rows.append({
            "frame_index": row["frame_index"],
            "timestamp": timestamp,
            "source_frame": row["frame"],
            "mask_archive": row["mask_archive"],
            "overlay": overlay,
            "observations": observations,
        })
        previous = gray

    track_rows = [{
        "track_id": track_id,
        "observation_count": len(observations),
        "start_timestamp": observations[0]["timestamp"],
        "end_timestamp": observations[-1]["timestamp"],
        "observed_frame_indices": [item["frame_index"] for item in observations],
    } for track_id, observations in tracks.items()]
    result = {
        "schema_version": 1,
        "source_proposals": str(manifest_path.resolve()),
        "video": source.get("video"),
        "max_missed_keyframes": max_missed,
        "tracks": track_rows,
        "frames": frame_rows,
    }
    (output / "tracks.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                        encoding="utf-8")
    counts = {status: 0 for status in ("linked", "linked_after_gap", "ambiguous_start")}
    for row in frame_rows:
        for item in row["observations"]:
            if item["status"] in counts:
                counts[item["status"]] += 1
    print(f"{len(frame_rows)} keyframes, {len(tracks)} tracks, "
          f"{counts['linked_after_gap']} links across gaps, "
          f"{counts['ambiguous_start']} starts with unresolved candidates")
    print(f"Output: {output / 'tracks.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposals", type=Path, required=True, help="Step 1 proposals.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-missed", type=int, default=2,
                        help="Maximum intervening sampled frames for reacquisition")
    args = parser.parse_args()
    if args.max_missed < 0:
        parser.error("--max-missed must be nonnegative")
    if args.output.exists():
        parser.error(f"Output already exists. Choose a new directory: {args.output}")
    try:
        link_scene(args.proposals, args.output, args.max_missed)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Could not link scene proposals: {exc}\n")


if __name__ == "__main__":
    main()
