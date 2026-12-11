"""Answer "what happened to this object?" over a long video from the command line.

Examples:
  python scripts/object_history.py data/videos/lobby.mp4 --object bag --question "Who took the bag?"
  python scripts/object_history.py lobby.mp4 --object laptop --instance 3
  python scripts/object_history.py lobby.mp4 --object laptop --select 1260,0.41,0.62,0.47,0.70

The first run scans the whole video (about 0.3 s of GPU time per sampled second of video
with SAM 3.1 on an RTX 5060 Ti); the scan is cached, so later questions about the same
object take seconds to a minute.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--object", required=True, help="What to look for, e.g. 'laptop' or 'black backpack'.")
    parser.add_argument("--question", default="", help="The question; shapes which object instance is chosen.")
    parser.add_argument("--instance", type=int, help="Object number from an earlier answer.")
    parser.add_argument("--select", help="seconds,x1,y1,x2,y2 with the box in 0-1 image coordinates.")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "outputs" / "object_history")
    parser.add_argument("--sample-seconds", type=float, default=1.0)
    parser.add_argument("--max-instances", type=int, default=2)
    parser.add_argument("--describe", action="store_true", help="Describe people with Qwen2.5-VL (slower).")
    parser.add_argument("--json", action="store_true", help="Print the whole answer as JSON.")
    args = parser.parse_args(argv)

    from src.object_history.pipeline import HistoryRequest, describe_with_vlm, run_history

    selection = None
    if args.select:
        values = [float(v) for v in args.select.split(",")]
        if len(values) != 5:
            parser.error("--select needs five numbers: seconds,x1,y1,x2,y2")
        selection = tuple(values)
    request = HistoryRequest(
        video=args.video, object_phrase=args.object, question=args.question, instance=args.instance,
        selection=selection, cache_dir=args.cache_dir, sample_seconds=args.sample_seconds,
        max_instances=args.max_instances, describe_people=args.describe,
    )
    describer = None
    if args.describe:
        def describer(path, _cache={}):
            if "vlm" not in _cache:
                from src.reasoning.vlm import VisionLanguageModel

                _cache["vlm"] = describe_with_vlm(VisionLanguageModel())
            return _cache["vlm"](path)

    last = {}

    def progress(stage, fraction, message):
        if last.get("message") != message:
            print(f"[{stage}] {message}", file=sys.stderr, flush=True)
            last["message"] = message

    result = run_history(request, progress=progress, describer=describer)
    if args.json:
        print(json.dumps(result, indent=2, default=str))
        return 0
    print()
    print(result["answer"])
    print()
    for event in result.get("events", []):
        from src.object_history.geometry import format_time

        span = format_time(event["start"]) if event["start"] == event["end"] else \
            f"{format_time(event['start'])}-{format_time(event['end'])}"
        print(f"  {span:>16}  {event['text']}")
        for item in event.get("evidence", []):
            print(f"  {'':>16}    {format_time(item['t'])}  {item['caption']}: {Path(result['run_dir']) / item['image']}")
    print(f"\nEvidence and answer.json: {result['run_dir']}")
    print(f"Timings (s): {result['timings']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
