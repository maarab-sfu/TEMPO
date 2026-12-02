"""Compare clean-frame and on-demand SAM 3.1 answers on the same scene index."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def final_answer(log_path, question):
    # The existing commands print model diagnostics followed by one pretty-printed JSON object.
    log = log_path.read_text(encoding="utf-8", errors="replace")
    for start in reversed(list(re.finditer(r"^\{", log, flags=re.MULTILINE))):
        try:
            answer, _ = json.JSONDecoder().raw_decode(log[start.start():])
        except json.JSONDecodeError:
            continue
        if (isinstance(answer, dict) and answer.get("question") == question
                and isinstance(answer.get("status"), str) and isinstance(answer.get("answer"), str)
                and isinstance(answer.get("evidence"), list)):
            return answer
    raise ValueError("The command did not print an answer JSON object")


def run_arm(command, question, folder, arm):
    log = folder / f"{arm}.log"
    print(f"  {arm}: running (log: {log})", flush=True)
    start = perf_counter()
    with log.open("x", encoding="utf-8") as stream:
        completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    elapsed = round(perf_counter() - start, 3)
    result = {"elapsed_seconds": elapsed, "exit_code": completed.returncode, "log": str(log)}
    if completed.returncode == 0:
        try:
            result["answer"] = final_answer(log, question)
        except ValueError as exc:
            result["error"] = str(exc)
    else:
        result["error"] = f"Command exited with code {completed.returncode}"
    write_json(folder / f"{arm}.json", result)
    print(f"  {arm}: {result.get('error') or result['answer']['status']} in {elapsed:.1f}s", flush=True)
    return result


def selected_indices(run):
    return run.get("answer", {}).get("retrieval", {}).get("selected_frame_indices")


def review_row(case):
    clean = case["arms"]["clean"]
    tracked = case["arms"]["on_demand"]
    warm = case["arms"].get("repeat_on_demand", {})
    row = {
        "case_id": case["id"], "clip": case["clip"], "kind": case["kind"],
        "question": case["question"], "reference_answer": case.get("reference_answer") or "",
        "reference_note": case.get("reference_note") or "",
        "same_input_frames": case["same_input_frames"],
    }
    for label, run in (("clean", clean), ("on_demand", tracked)):
        answer = run.get("answer", {})
        row.update({
            f"{label}_status": answer.get("status", "error"),
            f"{label}_answer": answer.get("answer") or run.get("error"),
            f"{label}_citations": "; ".join(
                f"{entry['timestamp']:.3f}s [frame {entry['source_frame_index']}]"
                for entry in answer.get("evidence", [])
            ),
            f"{label}_seconds": run["elapsed_seconds"],
            f"{label}_answer_correct": "",
            f"{label}_citations_support_answer": "",
        })

    segmentation = tracked.get("answer", {}).get("segmentation", {})
    warm_runs = warm.get("answer", {}).get("segmentation", {}).get("runs", [])
    runs = segmentation.get("runs", [])

    def cache_hits(items):
        valid = [item["cache_hit"] for item in items if "cache_hit" in item]
        return f"{sum(valid)}/{len(valid)}" if valid else ""

    row.update({
        "objects": "; ".join(segmentation.get("objects", [])),
        "tracking_hints": segmentation.get("hints_used", ""),
        "tracking_statuses": "; ".join(item["status"] for item in runs),
        "tracker_manifests": "; ".join(item["results_json"] for item in runs if item.get("results_json")),
        "cache_hits": cache_hits(runs),
        "repeat_cache_hits": cache_hits(warm_runs),
        "repeat_seconds": warm.get("elapsed_seconds", ""),
        "intended_instance_tracked": "",
        "review_notes": "",
    })
    return row


def load_cases(path, clip_filter, case_filter):
    data = read_json(path)
    clips = data["clips"]
    if not isinstance(clips, list) or any(not isinstance(clip, dict) for clip in clips):
        raise ValueError("Expected a clips list of objects in the case file.")
    clips_seen, case_ids = set(), set()
    selected = []
    for clip in clips:
        name = clip["id"]
        if not isinstance(name, str) or name in clips_seen:
            raise ValueError(f"Missing or duplicate clip ID: {name}")
        clips_seen.add(name)
        for case in clip["cases"]:
            case_id = case["id"]
            if (not isinstance(case_id, str) or not re.fullmatch(r"[a-z][a-z0-9_-]*", case_id)
                    or case_id in case_ids):
                raise ValueError(f"Invalid or duplicate case ID: {case_id}")
            case_ids.add(case_id)
            question = case["question"]
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"A question is required for {case_id}")
            if (not clip_filter or name in clip_filter) and (not case_filter or case_id in case_filter):
                selected.append((clip, case))
    if set(clip_filter) - clips_seen or set(case_filter) - case_ids or not selected:
        raise ValueError("The requested --clip or --case did not match the case file.")
    return selected


def evaluate(args, selected, scripts):
    checkpoint = args.checkpoint.resolve(strict=True)
    clean_script = scripts / "describe_scene_windows.py"
    tracked_script = scripts / "query_scene_objects.py"
    for script in (clean_script, tracked_script, scripts / "track_scene_sam31.py"):
        if not script.is_file():
            raise ValueError(f"Missing {script}. Keep this runner beside the VideoMind scripts.")
    prepared = []
    for clip, case in selected:
        index_path = Path(clip["index"]).resolve()
        if not index_path.is_file():
            raise ValueError(f"{clip['id']}: index not found at {index_path}. "
                             "Update the case file or select a prepared clip with --clip.")
        video = clip.get("video")
        if video is not None:
            video = str(Path(video).resolve(strict=True))
        index = read_json(index_path)
        model = index.get("model") or "Qwen/Qwen2.5-VL-3B-Instruct"
        prepared.append((clip, case, index_path, model, video))

    output = args.output.resolve()
    output.mkdir(parents=True)
    cache = (args.cache or output / "sam31_cache").resolve()
    summary = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "case_file": str(args.cases.resolve()), "checkpoint": str(checkpoint), "cache": str(cache),
        "script_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in (clean_script, tracked_script, scripts / "track_scene_sam31.py")},
        "cases": [],
    }
    summary_path = output / "summary.json"
    for clip, case, index, model, video in prepared:
        folder = output / case["id"]
        folder.mkdir()
        question = case["question"]
        common = ["--index", str(index), "--question", question, "--mode", "clean", "--model", model]
        clean = [sys.executable, "-X", "utf8", "-u", str(clean_script), *common]
        tracked = [sys.executable, "-X", "utf8", "-u", str(tracked_script), *common,
                   "--checkpoint", str(checkpoint), "--cache", str(cache)]
        if video:
            tracked.extend(["--video", video])
        print(f"{case['id']}: {question}", flush=True)
        arms = {
            "clean": run_arm(clean, question, folder, "clean"),
            "on_demand": run_arm(tracked, question, folder, "on_demand"),
        }
        if args.repeat_on_demand:
            arms["repeat_on_demand"] = run_arm(tracked, question, folder, "repeat_on_demand")
        clean_frames = selected_indices(arms["clean"])
        tracked_frames = selected_indices(arms["on_demand"])
        same = None if clean_frames is None or tracked_frames is None else clean_frames == tracked_frames
        summary["cases"].append({
            **case, "clip": clip["id"], "index": str(index), "model": model,
            "same_input_frames": same, "arms": arms,
        })
        write_json(summary_path, summary)

    summary["paired_same_frames"] = sum(case["same_input_frames"] is True for case in summary["cases"])
    summary["paired_nonempty_frames"] = sum(
        case["same_input_frames"] is True and bool(selected_indices(case["arms"]["clean"]))
        for case in summary["cases"]
    )
    summary["finished_at"] = datetime.now(timezone.utc).isoformat()
    write_json(summary_path, summary)
    rows = [review_row(case) for case in summary["cases"]]
    with (output / "review.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{summary['paired_nonempty_frames']}/{len(rows)} pairs used the same nonempty input frames.")
    print(f"Review: {output / 'review.csv'}")


def main():
    scripts = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=scripts / "scene_qa_cases.json")
    parser.add_argument("--clip", action="append", default=[], help="Clip ID. Repeat to select more clips.")
    parser.add_argument("--case", action="append", default=[], help="Case ID. Repeat to select more cases.")
    parser.add_argument("--output", type=Path, required=True, help="New folder for logs and review outputs.")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/sam3.1_multiplex.pt"))
    parser.add_argument("--cache", type=Path, help="Optional existing SAM 3.1 cache directory.")
    parser.add_argument("--repeat-on-demand", action="store_true", help="Repeat each on-demand run to check cache reuse.")
    args = parser.parse_args()
    try:
        evaluate(args, load_cases(args.cases, args.clip, args.case), scripts)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Evaluation could not proceed: {exc}\n")


if __name__ == "__main__":
    main()
