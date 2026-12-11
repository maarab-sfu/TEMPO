"""Score the object-history pipeline against MEVA ground truth.

  python scripts/fetch_meva_demo.py          # once: video + ground truth
  python scripts/eval_object_history.py      # scans once (~9 min on an RTX 5060 Ti), then ~1 min per case

For every case the chosen object must be the annotated one (put-down / removal times
inside the measured intervals), and the person the pipeline names for each hand-over
must be the annotated actor (box overlap at the evidence time). Whether the taker is the
same person as the owner is checked against the case's ``same_person``.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from src.object_history.geometry import box_iou, format_time  # noqa: E402

PLACING = {"person_puts_down_object", "person_abandons_package", "person_carries_heavy_object"}
TAKING = {"person_picks_up_object", "person_steals_object"}


def find_event(truth, seconds, kinds, tolerance=1.5):
    events = [e for e in truth["events"] if e["activity"] in kinds and abs(e["start"] - seconds) <= tolerance]
    return min(events, key=lambda e: abs(e["start"] - seconds)) if events else None


def person_matches(person, event, min_iou=0.3, max_gap=1.0):
    """'yes'/'no' when the named person can be compared with the annotated actor, else 'n/a'."""
    if not person or not person.get("box"):
        return "no"
    if not event or not event["people"]:
        return "n/a"
    best, compared = 0.0, False
    for actor in event["people"]:
        if not actor["boxes"]:
            continue
        t, *box = min(actor["boxes"], key=lambda row: abs(row[0] - person["crop_t"]))
        if abs(t - person["crop_t"]) <= max_gap:
            compared = True
            best = max(best, box_iou(person["box"], box))
    if not compared:
        return "n/a"
    return "yes" if best >= min_iou else "no"


def inside(seconds, interval, slack=2.0):
    return interval is not None and interval[0] - slack <= seconds <= interval[1] + slack


def score_case(case, result, truth):
    instance = result.get("instance") or {}
    summary = instance.get("summary") or {}
    row = {"case": case["name"], "question": case["question"], "object": instance.get("id"),
           "answer": result.get("answer")}
    row["placed_time"] = inside(case["placed"], summary.get("arrival"))
    placement = instance.get("placement") or {}
    annotated = case.get("annotated_placed", case["placed"])
    row["placer"] = person_matches(placement.get("person"), find_event(truth, annotated, PLACING))
    if case.get("removed") is None:
        row["removed_time"] = summary.get("departure") is None
        row["taker"] = "n/a"
        row["identity"] = "n/a"
    else:
        row["removed_time"] = inside(case["removed"], summary.get("departure"))
        removal = instance.get("removal") or {}
        row["taker"] = person_matches(removal.get("person"), find_event(truth, case["removed"], TAKING))
        verdict = (instance.get("identity") or {}).get("verdict", "unknown")
        expected_same = case.get("same_person")
        row["identity_verdict"] = verdict
        if expected_same is None:
            row["identity"] = "n/a"
        elif expected_same:
            row["identity"] = "yes" if verdict == "likely_same" else "no"
        else:
            row["identity"] = "no" if verdict == "likely_same" else "yes"
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", type=Path, default=ROOT / "data" / "benchmarks" / "object_history_meva.json")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "datasets" / "meva_demo")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "outputs" / "object_history")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "object_history_eval")
    parser.add_argument("--only", nargs="*", help="Run only these case names.")
    args = parser.parse_args(argv)

    from src.object_history.pipeline import HistoryRequest, run_history
    from src.object_history.segmenter import Sam31Segmenter

    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    truth = json.loads((args.data / f"gt_{cases['camera']}.json").read_text(encoding="utf-8"))
    video = args.data / truth["video"]
    if not video.is_file():
        parser.error(f"{video} is missing; run scripts/fetch_meva_demo.py first")
    segmenter = Sam31Segmenter()

    def progress(stage, fraction, message):
        if stage == "scan" and int(fraction * 1000) % 50 == 0:
            print(f"  [{stage}] {message}", flush=True)

    rows = []
    for case in cases["cases"]:
        if args.only and case["name"] not in args.only:
            continue
        print(f"{case['name']}: {case['question']}", flush=True)
        result = run_history(HistoryRequest(video=video, object_phrase=cases["object_phrase"],
                                            question=case["question"], cache_dir=args.cache_dir),
                             progress=progress, segmenter=segmenter)
        row = score_case(case, result, truth)
        row["seconds"] = result["timings"]["total"]
        rows.append(row)
        print(f"  object #{row['object']}  placed time {row['placed_time']}  placer {row['placer']}  "
              f"removed time {row['removed_time']}  taker {row['taker']}  identity {row['identity']}  "
              f"({format_time(row['seconds'])})", flush=True)

    checks = ("placed_time", "placer", "removed_time", "taker", "identity")
    print("\nsummary")
    for check in checks:
        values = [r[check] for r in rows if r[check] != "n/a"]
        passed = sum(v is True or v == "yes" for v in values)
        print(f"  {check:13s} {passed}/{len(values)}")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"meva_{cases['camera']}_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
