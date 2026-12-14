"""Asked about a moment, without options: is the recogniser's first choice among all ten actions right?

    python scripts/eval_action_moment.py --split actions_dev

The questions `now` of make_questions.py, on the memory's own tracks (run eval_questions.py first: it builds them).
"First choice" is the most probable action over three close-ups at -0.5, 0 and +0.5 s. Other labels of the same person
at that moment are not counted as right, so this is the stricter reading.
"""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import numpy as np  # noqa: E402

from eval_questions import BENCH, OUT, action_interval, asked_moment, marked_rows  # noqa: E402
from src.object_history import video as videos  # noqa: E402
from src.video_memory.actions import ACTIONS, MOMENT_LIMIT, ActionRecogniser  # noqa: E402
from src.video_memory.ask import open_memory  # noqa: E402
from src.video_memory.build import memory_folder  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("actions", "actions_small", "actions_dev"), default="actions_dev")
    args = parser.parse_args()
    questions = json.loads((BENCH / f"people_questions_{args.split}.json").read_text(encoding="utf-8"))
    questions = [q for q in questions if q["kind"] == "now"]
    network, memories, seen = ActionRecogniser(), {}, []
    for q in questions:
        path = ROOT / q["path"]
        memory = memories.setdefault(path, None) or open_memory(memory_folder(path, OUT / "memory"))
        memories[path] = memory
        t, rows = asked_moment(q), marked_rows(q, memory)
        seen.append(network(videos.probe(path), [(t + d, rows) for d in (-0.5, 0.0, 0.5)]).mean(axis=0))
    seen, truth = np.array(seen), np.array([q["options"][q["answer"]] for q in questions])
    cameras = np.array([q["group"] for q in questions])
    first = np.array(ACTIONS)[seen.argmax(axis=1)]
    right, out = (first == truth).astype(float), {}
    out["first choice"] = {"n": len(right), "plain": 100 * right.mean(), "by_action": action_interval(right, truth, cameras),
                           "actions": {a: 100 * right[truth == a].mean() for a in np.unique(truth)}}
    for limit in sorted({0.3, 0.5, 0.7, 0.8, 0.9, MOMENT_LIMIT}):
        said = seen.max(axis=1) >= limit
        out[f"said from {limit}"] = {"said": 100 * float(said.mean()), "right": 100 * float(right[said].mean())}
    print(json.dumps(out, indent=1))
    (ROOT / "outputs" / "actions" / f"moment_{args.split}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
