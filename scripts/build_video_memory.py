"""Build the video memory (people, scenes, summaries) for one or more videos.

    python scripts/build_video_memory.py data/uploads/f998fdb0a0e9.mp4
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.video_memory.build import DEFAULT_CACHE, MemoryConfig, Models, build_memory, count_people, load_memory  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--scene-seconds", type=float, default=MemoryConfig.scene_seconds)
    args = parser.parse_args()

    models = Models()
    last = [0.0]

    def progress(stage, fraction, message):
        now = time.time()
        if now - last[0] >= 5 or stage == "done":
            print(f"[{time.strftime('%H:%M:%S')}] {stage:8s} {100 * fraction:5.1f}%  {message}", flush=True)
            last[0] = now

    for video in args.videos:
        started = time.time()
        folder = build_memory(video, args.cache_dir, MemoryConfig(scene_seconds=args.scene_seconds), models, progress)
        memory = load_memory(folder)
        print(f"{video.name}: {count_people(memory['people'])} people, {len(memory['scenes'])} scene notes, "
              f"{time.time() - started:.0f}s -> {folder}")
        print("timings:", memory["timings"])
        print("summary:", memory["summary"])


if __name__ == "__main__":
    main()
