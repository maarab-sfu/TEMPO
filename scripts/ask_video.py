"""Ask a question about a video from the command line (builds the video memory first if needed).

    python scripts/ask_video.py data/uploads/f998fdb0a0e9.mp4 "What does the woman in blue do in the first 5 minutes?"
    python scripts/ask_video.py lobby.mp4 "Summarize the video"
    python scripts/ask_video.py lobby.mp4 "Who took the laptop?"      # handed to the object-history pipeline
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.video_memory import ask as asking  # noqa: E402
from src.video_memory.build import DEFAULT_CACHE, Models, build_memory  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("question")
    parser.add_argument("--person", type=int, help="tell the story of this person id instead of searching")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--json", action="store_true", help="print the whole result")
    args = parser.parse_args()

    models = Models()
    folder = build_memory(args.video, args.cache_dir, models=models,
                          progress=lambda stage, fraction, message: print(f"  {stage}: {message}", flush=True))

    def object_runner(phrase, question):
        from src.object_history.pipeline import HistoryRequest, run_history

        request = HistoryRequest(video=args.video, object_phrase=phrase, question=question, describe_people=False)
        return run_history(request, segmenter=lambda: models.get("segmenter"))

    if args.person is not None:
        result = asking.ask_about_person(folder, args.question, args.person, models)
    else:
        result = asking.ask(folder, args.question, models, object_runner=object_runner)
    if args.json:
        print(json.dumps(result, indent=1, default=str))
        return
    print(f"\n[{result['route']}{' · ' + result['phrase'] if result.get('phrase') else ''}]")
    print(result.get("answer"))
    for fact in result.get("facts", []):
        print(f"  - {fact}")
    if result.get("candidates"):
        print("Other candidates (use --person ID):",
              ", ".join(f"#{c['id']} {asking.text.clock(c['first_seen'])} {c.get('label') or ''}".strip()
                        for c in result["candidates"][:5]))
    print(f"Evidence: {result.get('run_dir')}")


if __name__ == "__main__":
    main()
