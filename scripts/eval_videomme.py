"""Video-MME long-video subset: video memory vs. a uniform-frame baseline, same model.

Both answer with the local Qwen2.5-VL-3B:
    baseline  16 frames sampled evenly over the whole video
    memory    video summary + per-minute notes + 8 frames retrieved by CLIP for the question

Video-MME: Fu et al., "Video-MME: The First-Ever Comprehensive Evaluation Benchmark of
Multi-modal LLMs in Video Analysis", CVPR 2025 (https://video-mme.github.io). No subtitles are used.

    python scripts/fetch_videomme.py --count 6
    python scripts/eval_videomme.py
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.video_memory import ask as asking  # noqa: E402
from src.video_memory.build import DEFAULT_CACHE, Models, build_memory  # noqa: E402

PROMPT = "Answer with the option's letter only."


def baseline(memory, question, options, vlm, count=16):
    scan = memory.scan()
    samples = scan.samples
    picks = [samples[round(i * (len(samples) - 1) / (count - 1))] for i in range(count)]
    frames = [{"image_path": str(scan.image_path(s)), "timestamp": float(s.t)} for s in picks]
    raw = vlm.answer_video_frames(frames, f"Question: {question}\nOptions:\n" + "\n".join(options) + f"\n{PROMPT}",
                                  max_new_tokens=8)
    return asking.option_letter(raw), raw


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subset", type=Path, default=ROOT / "data/benchmarks/videomme/subset.json")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/video_memory/eval_videomme.json")
    args = parser.parse_args()

    rows = json.loads(args.subset.read_text(encoding="utf-8"))
    models = Models()
    results = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else {"questions": {}, "builds": {}}
    by_video = defaultdict(list)
    for row in rows:
        by_video[row["video"]].append(row)
    last = [0.0]

    def progress(stage, fraction, message):
        if time.time() - last[0] > 30:
            print(f"  [{time.strftime('%H:%M:%S')}] {stage} {100 * fraction:.0f}% {message}", flush=True)
            last[0] = time.time()

    for video, questions in by_video.items():
        print(f"{video}: building memory", flush=True)
        started = time.time()
        folder = build_memory(ROOT / video, args.cache_dir, models=models, progress=progress)
        memory = asking.open_memory(folder)
        results["builds"].setdefault(video, {"seconds": round(time.time() - started), "duration": memory.duration,
                                             "people": len(memory.people), "scenes": len(memory.data["scenes"]),
                                             "timings": memory.data.get("timings")})
        for row in questions:
            if row["question_id"] in results["questions"]:
                continue
            base, base_raw = baseline(memory, row["question"], row["options"], models.get("vlm"))
            mine, mine_raw, used = asking.answer_choice(memory, row["question"], row["options"], models)
            results["questions"][row["question_id"]] = {
                "video": row["videoID"], "domain": row["domain"], "task_type": row["task_type"],
                "answer": row["answer"], "baseline": base, "memory": mine, "baseline_raw": base_raw,
                "memory_raw": mine_raw, "memory_frames": used}
            print(f"  {row['question_id']} {row['task_type']}: truth {row['answer']} baseline {base} memory {mine}",
                  flush=True)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(results, indent=1), encoding="utf-8")

    answered = list(results["questions"].values())
    summary = {"questions": len(answered), "videos": len(results["builds"])}
    for method in ("baseline", "memory"):
        summary[method] = round(sum(q[method] == q["answer"] for q in answered) / max(1, len(answered)), 3)
    by_task = defaultdict(lambda: [0, 0, 0])
    for q in answered:
        by_task[q["task_type"]][0] += 1
        by_task[q["task_type"]][1] += q["baseline"] == q["answer"]
        by_task[q["task_type"]][2] += q["memory"] == q["answer"]
    summary["by_task"] = {k: {"n": v[0], "baseline": v[1], "memory": v[2]} for k, v in sorted(by_task.items())}
    results["summary"] = summary
    args.out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
