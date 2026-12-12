"""Evaluate the video memory on MEVA (bus camera G331, 30 minutes).

Two checks, both scored automatically:

1. Described-person questions (data/benchmarks/video_memory_meva.json): the person the
   system follows must match hand-checked boxes of the asked-about person.
2. MEVA activities (Kitware annotations): for people annotated sitting down, standing up,
   texting, talking, reading, entering or leaving, is the person tracked at that moment,
   do the memory's facts show the event (stop / first seen / last seen), and does the
   system's story of that person, told for the activity window, name the action?
   The same story is told for a random other person in the same window as a control,
   so keyword hits can be compared with chance.

    python scripts/eval_video_memory.py --video data/datasets/meva_demo/meva_bus.G331.30min.mp4
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import re
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.object_history.geometry import box_iou  # noqa: E402
from src.video_memory import ask as asking  # noqa: E402
from src.video_memory.build import DEFAULT_CACHE, Models, build_memory  # noqa: E402
from src.video_memory.people import stretches  # noqa: E402

KEYWORDS = {
    "person_sits_down": r"\b(sit|sits|sitting|seated|sat)\b",
    "person_stands_up": r"\b(stands? up|standing up|gets? up|getting up|rises|rising|stood up)\b",
    "person_texts_on_phone": r"\b(phone|texting|smartphone|cell)\b",
    "person_talks_on_phone": r"\b(phone|call|calling)\b",
    "person_talks_to_person": r"\b(talk\w*|convers\w*|chat\w*|speak\w*|interact\w*)\b",
    "person_reads_document": r"\b(read\w*|document|paper|book|newspaper|magazine)\b",
    "person_enters_scene_through_structure": r"\b(enter\w*|comes? in|walks? in|arriv\w*)\b",
    "person_exits_scene_through_structure": r"\b(leav\w*|exit\w*|walks? out|goes out|departs?)\b",
}


# -- MEVA annotations ----------------------------------------------------------------------

def load_activities(truth, repo, width):
    """[(activity, t_start, t_end, {time: box})] for each annotated actor, in video seconds and pixels."""
    from fetch_meva_demo import parse_clip

    fps = truth["fps"]
    out = []
    for clip in truth["clips"]:
        scale = width / clip.get("width", 1920)  # MEVA boxes are in the clip's own pixels
        parsed = parse_clip(repo, clip["name"])
        if parsed is None:
            continue
        _, tracks, _ = parsed
        path = next(repo.glob(f"annotation/DIVA-phase-2/MEVA/**/{clip['name']}.activities.yml"))
        for line in path.open(encoding="utf-8"):
            line = line.strip()
            if not line.startswith("- {'act'"):
                continue
            act = ast.literal_eval(line[2:])["act"]
            name = next(iter(act["act2"]))
            if name not in KEYWORDS:
                continue
            for actor in act["actors"]:
                start, end = actor["timespan"][0]["tsr0"]
                frames = tracks.get(actor["id1"], {})
                boxes = {(clip["offset_frames"] + f) / fps: tuple(v * scale for v in box)
                         for f, box in frames.items() if start <= f <= end and (f - start) % 15 == 0}
                if boxes:
                    out.append((name, (clip["offset_frames"] + start) / fps, (clip["offset_frames"] + end) / fps,
                                boxes))
    return out


def track_for(memory, boxes, min_iou=0.3):
    """The memory track that overlaps the annotated boxes most often (index, matched fraction)."""
    hits = defaultdict(int)
    for t, box in boxes.items():
        for index, person in enumerate(memory.people):
            if not person["first_seen"] - 1 <= t <= person["last_seen"] + 1:
                continue
            row = min(person["track"], key=lambda r: abs(r[0] - t))
            if abs(row[0] - t) <= 1.0 and box_iou(row[1:5], box) >= min_iou:
                hits[index] += 1
    if not hits:
        return None, 0.0
    index = max(hits, key=hits.get)
    return index, hits[index] / len(boxes)


def structural(memory, name, person, start, end):
    """Does the timeline of this person (all their tracks) show the event itself?"""
    timeline = stretches([p for p in memory.people if p["identity"] == person["identity"]], tuple(memory.data["size"]))
    if name == "person_enters_scene_through_structure":
        return any(abs(s["first_seen"] - start) <= 5 for s in timeline)
    if name == "person_exits_scene_through_structure":
        return any(abs(s["last_seen"] - end) <= 5 for s in timeline)
    stops = [stop for s in timeline for stop in s["stops"]]
    if name == "person_sits_down":
        return any(abs(s["start"] - end) <= 10 for s in stops)
    if name == "person_stands_up":
        return any(abs(s["end"] - start) <= 10 for s in stops)
    return None


def activity_eval(memory, activities, models, per_type, seed):
    rng = random.Random(seed)
    by_type = defaultdict(list)
    for item in activities:
        by_type[item[0]].append(item)
    rows = []
    for name, items in sorted(by_type.items()):
        rng.shuffle(items)
        for activity, start, end, boxes in items[:per_type]:
            index, matched = track_for(memory, boxes)
            row = {"activity": activity, "start": round(start, 1), "end": round(end, 1), "tracked": index is not None,
                   "matched_fraction": round(matched, 2)}
            if index is not None:
                person = memory.people[index]
                row["track"] = person["id"]
                row["structural"] = structural(memory, activity, person, start, end)
                question = (f"What does this person do between {asking.text.clock(max(0, start - 5))} and "
                            f"{asking.text.clock(end + 5)}?")
                story = asking.ask_about_person(memory, question, person["id"], models)
                row["answer"] = story["answer"]
                row["mentions"] = bool(re.search(KEYWORDS[activity], story["answer"].lower()))
                others = [p for p in memory.people if p["identity"] != person["identity"]
                          and p["first_seen"] <= end and p["last_seen"] >= start]
                if others:
                    other = rng.choice(others)
                    control = asking.ask_about_person(memory, question, other["id"], models)
                    row["control_mentions"] = bool(re.search(KEYWORDS[activity], control["answer"].lower()))
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "answer"}), flush=True)
    return rows


def summarise_activities(rows):
    table = {}
    for name in sorted({r["activity"] for r in rows}):
        group = [r for r in rows if r["activity"] == name]
        tracked = [r for r in group if r["tracked"]]
        structural_rows = [r for r in tracked if r.get("structural") is not None]
        controls = [r for r in tracked if "control_mentions" in r]
        table[name] = {
            "n": len(group),
            "tracked": round(len(tracked) / len(group), 2),
            "event_in_facts": round(sum(r["structural"] for r in structural_rows) / len(structural_rows), 2)
            if structural_rows else None,
            "story_mentions": round(sum(r["mentions"] for r in tracked) / len(tracked), 2) if tracked else None,
            "control_mentions": round(sum(r["control_mentions"] for r in controls) / len(controls), 2)
            if controls else None,
        }
    return table


# -- described-person questions ------------------------------------------------------------

def person_eval(memory, cases, models):
    rows = []
    for case in cases:
        result = asking.ask(memory, case["question"], models)
        chosen = {p["id"]: p for p in memory.people if p["id"] in (result.get("person") or {}).get("tracks", [])}
        truth = [(row[0], row[1:5]) for row in case["truth"]]
        covered = 0
        for t, box in truth:
            if any(p["first_seen"] - 1 <= t <= p["last_seen"] + 1 and
                   box_iou(min(p["track"], key=lambda r: abs(r[0] - t))[1:5], box) >= 0.3 for p in chosen.values()):
                covered += 1
        seed = (result.get("person") or {}).get("id")
        seed_ok = seed in chosen and any(
            box_iou(min(chosen[seed]["track"], key=lambda r: abs(r[0] - t))[1:5], box) >= 0.3
            for t, box in truth if chosen[seed]["first_seen"] - 1 <= t <= chosen[seed]["last_seen"] + 1)
        # A chosen track is wrong if, at an annotated moment inside its span, it is somewhere else.
        verdicts = {}
        for pid, person in chosen.items():
            inside = [(t, box) for t, box in truth if person["first_seen"] - 1 <= t <= person["last_seen"] + 1]
            if inside:
                verdicts[pid] = any(box_iou(min(person["track"], key=lambda r: abs(r[0] - t))[1:5], box) >= 0.3
                                    for t, box in inside)
        rows.append({"id": case["id"], "question": case["question"], "route": result["route"],
                     "window": result["window"], "status": result["status"], "seed_is_target": bool(seed_ok),
                     "truth_covered": round(covered / len(truth), 2), "tracks": sorted(chosen),
                     "tracks_right": sorted(p for p, ok in verdicts.items() if ok),
                     "tracks_wrong": sorted(p for p, ok in verdicts.items() if not ok),
                     "answer": result.get("answer"), "candidates": [
                         {k: c[k] for k in ("id", "score", "verified", "label")} for c in result.get("candidates", [])]})
        print(json.dumps({k: v for k, v in rows[-1].items() if k not in {"answer", "candidates"}}), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", type=Path, default=ROOT / "data/datasets/meva_demo/meva_bus.G331.30min.mp4")
    parser.add_argument("--truth", type=Path, default=ROOT / "data/datasets/meva_demo/gt_bus.G331.json")
    parser.add_argument("--repo", type=Path, default=ROOT / "data/datasets/meva_demo/meva-data-repo")
    parser.add_argument("--cases", type=Path, default=ROOT / "data/benchmarks/video_memory_meva.json")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--per-type", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/video_memory/eval_meva.json")
    parser.add_argument("--skip-activities", action="store_true")
    args = parser.parse_args()

    models = Models()
    folder = build_memory(args.video, args.cache_dir, models=models, progress=lambda *a: None)
    memory = asking.open_memory(folder)
    truth = json.loads(args.truth.read_text(encoding="utf-8"))
    report = {"video": str(args.video), "memory": str(folder)}

    cases = json.loads(args.cases.read_text(encoding="utf-8"))["cases"]
    report["people"] = person_eval(memory, cases, models)
    if not args.skip_activities:
        activities = load_activities(truth, args.repo, memory.data["size"][0])
        rows = activity_eval(memory, activities, models, args.per_type, args.seed)
        report["activities"] = {"summary": summarise_activities(rows), "rows": rows}
        print(json.dumps(report["activities"]["summary"], indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
