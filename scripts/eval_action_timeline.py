"""How good are the actions that TEMPO reports by itself, without a question and without options?

    python scripts/eval_action_timeline.py look --split actions_dev    # the recogniser on every tracked person, once a second
    python scripts/eval_action_timeline.py limits                      # least probability per action, from actions_dev only
    python scripts/eval_action_timeline.py score --split actions       # with the limits in src/video_memory/actions.py

Short actions are counted as events: a reported one is right if MEVA labels that action for that person within 2 s, a
labelled one is found if it is reported. Lasting ones are counted in seconds. People come from the memory's own tracks,
so a lost or swapped person counts as a mistake. Labels of people who are too small to be judged are left out.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import numpy as np  # noqa: E402

from eval_questions import OUT, person_at  # noqa: E402
import make_questions  # noqa: E402
from src.object_history import video as videos  # noqa: E402
from src.video_memory import actions  # noqa: E402
from src.video_memory.ask import open_memory  # noqa: E402
from src.video_memory.build import memory_folder  # noqa: E402

KEPT = ROOT / "outputs" / "actions"
NEAR = 2.0


def memory_of(folder, camera):
    return open_memory(memory_folder(folder / f"meva_{camera}.30min.mp4", OUT / "memory"))


def look(split):
    network = actions.ActionRecogniser()
    for folder, camera in make_questions.MEVA[split]:
        target = KEPT / f"seen_{camera}.npz"
        if target.is_file():
            continue
        path = folder / f"meva_{camera}.30min.mp4"
        if not memory_folder(path, OUT / "memory").is_dir():
            print(camera, "has no memory: run eval_questions.py first")
            continue
        memory, info = memory_of(folder, camera), videos.probe(path)
        rows = defaultdict(list)
        for person in memory.people:
            rows[person["identity"]] += person["track"]
        wanted = sorted(((t, who, near) for who, r in rows.items()
                         for t, near in actions.moments_of(r, memory.data["size"][0])), key=lambda w: w[:2])
        scale = info.width / memory.data["size"][0]
        seen = network(info, [(t, [[r[0], *(v * scale for v in r[1:])] for r in near]) for t, _, near in wanted])
        np.savez(target, times=np.array([w[0] for w in wanted]), who=np.array([w[1] for w in wanted]),
                 seen=seen.astype(np.float32))
        print(camera, len(wanted), "close-ups", flush=True)


def labels_of(folder, camera, memory, stored):
    """[(action, start, end, identity or None)] of the labelled people who are large enough to be judged."""
    truth = json.loads((folder / f"gt_{camera}.json").read_text(encoding="utf-8"))
    samples = json.loads((folder / f"gt_people_{camera}.json").read_text(encoding="utf-8"))["samples"]
    boxes = defaultdict(dict)
    for t, rows in samples.items():
        for row in rows:
            boxes[row[0]][float(t)] = row[1:5]
    out = []
    for name, start, end, actor in make_questions.activities(folder, truth):
        known = [t for t in boxes.get(actor, {}) if start - 1 <= t <= end + 1]
        if not known:
            continue
        t = min(known, key=lambda t: abs(t - (start + end) / 2))
        box = boxes[actor][t]
        if box[3] - box[1] < actions.MIN_HEIGHT * 1.2:
            continue
        found = person_at(memory, t, box)
        out.append((make_questions.ACTIONS[name], start, end, None if found is None else memory.people[found]["identity"]))
    return out


def counts(events, labels, stored, action):
    """(right, reported, found, labelled): events for short actions, seconds for lasting ones."""
    mine = [label for label in labels if label[0] == action]
    if action not in actions.LASTING:
        reported = [(who, t) for who, rows in events.items() for t, _, a, _ in rows if a == action]
        right = sum(any(w == who and s - NEAR <= t <= e + NEAR for _, s, e, w in mine) for who, t in reported)
        found = sum(any(w == who and s - NEAR <= t <= e + NEAR for who, t in reported) for _, s, e, w in mine)
        return right, len(reported), found, len(mine)
    said, true, loose = set(), set(), set()
    for t, who in zip(stored["times"], stored["who"]):
        key = (int(who), round(float(t), 2))
        if any(a == action and s <= t <= e for s, e, a, _ in events.get(int(who), [])):
            said.add(key)
        for _, s, e, w in mine:
            if w == who and s <= t <= e:
                true.add(key)
            if w == who and s - NEAR <= t <= e + NEAR:
                loose.add(key)
    missed = sum(int(e - s) + 1 for _, s, e, w in mine if w is None)  # people the memory did not track
    return len(said & loose), len(said), len(said & true), len(true) + missed


def load(split):
    out = []
    for folder, camera in make_questions.MEVA[split]:
        path = KEPT / f"seen_{camera}.npz"
        if path.is_file():
            with np.load(path) as kept:
                stored = {k: kept[k] for k in kept.files}
            memory = memory_of(folder, camera)
            out.append((camera, stored, labels_of(folder, camera, memory, stored)))
    return out


def events_of(stored, limits):
    return {int(who): actions.timeline(stored["times"][stored["who"] == who], stored["seen"][stored["who"] == who], limits)
            for who in np.unique(stored["who"])}


def measure(videos_, limits):
    """{action: [precision, recall, reported, labelled]}; ``None`` where there is nothing to divide by."""
    total = defaultdict(lambda: np.zeros(4))
    for _, stored, labels in videos_:
        events = events_of(stored, limits)
        for action in limits:
            total[action] += counts(events, labels, stored, action)
    return {a: [100 * r / n if n else None, 100 * f / m if m else None, int(n), int(m)] for a, (r, n, f, m) in total.items()}


def show(result):
    print(f"{'':28}{'right':>8}{'found':>8}{'reported':>10}{'labelled':>10}")
    for action, (right, found, reported, labelled) in result.items():
        print(f"{action:28}" + "".join(f"{'-' if v is None else f'{v:.0f}%':>8}" for v in (right, found))
              + f"{reported:10}{labelled:10}" + ("  seconds" if action in actions.LASTING else ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("look", "limits", "score"))
    parser.add_argument("--split", choices=("actions", "actions_dev"), default="actions_dev")
    parser.add_argument("--least", type=float, default=80.0, help="limits: precision wanted on the development video")
    args = parser.parse_args()
    if args.action == "look":
        return look(args.split)
    if args.action == "score":
        result = {"all": measure(load(args.split), actions.LIMITS)}
        result.update({v[0]: measure([v], actions.LIMITS) for v in load(args.split)})
        for name, part in result.items():
            print("\n" + name)
            show(part)
        (KEPT / f"timeline_{args.split}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        return None
    data = load("actions_dev")
    for action in actions.ACTIONS:
        print("\n" + action)
        for limit in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97):
            right, found, reported, labelled = measure(data, {action: limit})[action]
            print(f"  {limit:.2f}  right {right or 0:5.1f}  found {found or 0:5.1f}  reported {reported}  labelled {labelled}"
                  + ("  <" if (right or 0) >= args.least else ""))
    return None


if __name__ == "__main__":
    main()
