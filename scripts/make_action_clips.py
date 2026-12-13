"""Cut short close-ups of labelled people out of MEVA, to teach and check the action recogniser.

    python scripts/make_action_clips.py --split train
    python scripts/make_action_clips.py --split val

A close-up is ``FRAMES`` pictures of one person over ``SECONDS`` seconds, stored as JPEGs in one .npz per MEVA clip.
Every 5-minute clip (0.1 to 0.3 GB) is downloaded, cut and deleted again. The splits share no day and no camera:
    train   five days, all cameras but those of val and test
    val     2018-03-15, two cameras
    test    whole videos, chosen by scripts/fetch_meva_test.py --actions; never read here
MEVA: Kitware Inc. and IARPA, CC BY 4.0, arXiv:2012.00914.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import subprocess
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from fetch_meva_demo import ACT_NAME, ACTOR, GEOM, TYPES, clip_url, download  # noqa: E402
from make_questions import ACTIONS  # noqa: E402
from src.video_memory.actions import FRAMES, SECONDS, cut, window  # noqa: E402

OUT = ROOT / "data" / "datasets" / "meva_actions"
REPO = OUT / "meva-data-repo"
NAMES = list(ACTIONS)
SHORT = {"person_sits_down", "person_stands_up", "person_puts_down_object", "person_picks_up_object",
         "person_enters_scene_through_structure", "person_exits_scene_through_structure"}
TEST_CAMERAS = {"school.G339", "bus.G506", "school.G424", "hospital.G341", "bus.G505", "school.G328"}
VAL_CAMERAS = {"bus.G331", "school.G336"}
DAYS = {"train": {"2018-03-05", "2018-03-07", "2018-03-09", "2018-03-11", "2018-03-12"}, "val": {"2018-03-15"}}
SIZE = (1280, 720)   # as the joined videos the system sees
MIN_HEIGHT = 60      # pixels of SIZE
PER_CLIP = 40        # close-ups of one action from one MEVA clip
CLIPS = {"train": 150, "val": 24}


def labelled():
    """{clip name: Counter of actions} of the whole annotation."""
    out = {}
    for path in REPO.glob("annotation/DIVA-phase-2/MEVA/**/*.activities.yml"):
        found = (ACT_NAME.search(line) for line in path.open(encoding="utf-8"))
        out[path.name.replace(".activities.yml", "")] = Counter(m[1] for m in found if m and m[1] in ACTIONS)
    return out


def choose(split):
    """Clips that together hold all actions: again and again the clip that adds most of what is rare so far."""
    def allowed(name):
        day, camera = name.split(".")[0], ".".join(name.split(".")[3:])
        return day in DAYS[split] and camera not in TEST_CAMERAS and (camera in VAL_CAMERAS) == (split == "val")

    pool = {n: c for n, c in labelled().items() if allowed(n) and c}
    have, cameras, chosen = Counter(), Counter(), []
    while pool and len(chosen) < CLIPS[split]:
        def gain(name):
            camera = ".".join(name.split(".")[3:])
            return sum(min(n, PER_CLIP) / (50 + have[a]) for a, n in pool[name].items()) / (1 + 0.1 * cameras[camera])
        best = max(sorted(pool), key=gain)
        for action, n in pool.pop(best).items():
            have[action] += min(n, PER_CLIP)
        cameras[".".join(best.split(".")[3:])] += 1
        chosen.append(best)
    return chosen


def read_labels(name):
    """(boxes {person: {frame: box}}, [(action, start, end, person)]) in the clip's frames and pixels."""
    geom = next(REPO.glob(f"annotation/DIVA-phase-2/MEVA/**/{name}.geom.yml"))
    people, boxes, acts = set(), defaultdict(dict), []
    for line in geom.with_name(f"{name}.types.yml").open(encoding="utf-8"):
        match = TYPES.search(line)
        if match and match[1] == "person":
            people.add(int(match[2]))
    for line in geom.open(encoding="utf-8"):
        match = GEOM.search(line)
        if match and int(match[5]) in people:
            boxes[int(match[5])][int(match[6])] = tuple(map(int, match.groups()[:4]))
    for line in geom.with_name(f"{name}.activities.yml").open(encoding="utf-8"):
        match = ACT_NAME.search(line)
        if match and match[1] in ACTIONS:
            acts += [(match[1], int(s), int(e), int(p)) for p, s, e in ACTOR.findall(line) if int(p) in people]
    return boxes, acts


def same_people(boxes):
    """{person number: representative}: MEVA numbers a person anew for every activity; equal boxes are one person."""
    parent = {p: p for p in boxes}

    def root(p):
        while parent[p] != p:
            p = parent[p]
        return p

    frames = defaultdict(list)
    for person, rows in boxes.items():
        for frame in rows:
            if frame % 15 == 0:
                frames[frame].append(person)
    both, close = Counter(), Counter()
    for frame, here in frames.items():
        for i, a in enumerate(here):
            for b in here[i + 1:]:
                p, q = boxes[a][frame], boxes[b][frame]
                w, h = min(p[2], q[2]) - max(p[0], q[0]), min(p[3], q[3]) - max(p[1], q[1])
                shared = max(0, w) * max(0, h)
                union = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - shared
                both[a, b] += 1
                close[a, b] += shared >= 0.7 * union
    for (a, b), n in both.items():
        if close[a, b] >= 0.8 * n:
            parent[root(a)] = root(b)
    return {p: root(p) for p in boxes}


def answers(acts, low, high):
    """1 / 0 / -1 (cannot say) for every action in the frames ``low`` to ``high``."""
    out = np.zeros(len(NAMES), np.int8)
    for action, start, end in acts:
        shared = min(high, end) - max(low, start)
        if shared <= -8:
            continue
        need = 0.6 * (end - start) if action in SHORT else 0.5 * min(high - low, end - start)
        k = NAMES.index(action)
        out[k] = 1 if shared >= max(need, 1) else (out[k] if out[k] == 1 else -1)
    return out


def plan(name, scale, rng, length=9000, fps=30):
    """[(person, middle frame, answers)] of the close-ups to cut: actions, and moments when nothing is labelled."""
    boxes, acts = read_labels(name)
    same = same_people(boxes)
    merged, done = defaultdict(dict), defaultdict(list)
    for person, rows in boxes.items():
        merged[same[person]].update(rows)
    for action, start, end, person in acts:
        if person in same:
            done[same[person]].append((action, start, end))
    half, taken, out = int(SECONDS * fps / 2), Counter(), []

    def add(person, middle, action):
        rows = merged[person]
        near = [f for f in range(middle - half, middle + half, 5) if f in rows]
        if middle < half or middle > length - half or len(near) < 6 or taken[action] >= PER_CLIP:
            return
        if np.median([rows[f][3] - rows[f][1] for f in near]) * scale < MIN_HEIGHT:
            return
        found = answers(done[person], middle - half, middle + half)
        if action is None and (found != 0).any():
            return
        taken[action] += 1
        out.append((person, middle, found))

    order = [(a, s, e, p) for p, rows in done.items() for a, s, e in rows]
    rng.shuffle(order)
    for action, start, end, person in order:
        if action in SHORT:
            add(person, (start + end) // 2 + rng.randint(-15, 15), action)
        else:
            for _ in range(1 + min(2, (end - start) // 300)):
                add(person, rng.randint(start, max(start, end)), action)
    for person, rows in merged.items():
        for _ in range(20):
            add(person, rng.choice(list(rows)), None)
    return merged, out


def one_clip(job):
    name, target = job
    if target.is_file():
        return name, 0
    cv2.setNumThreads(1)
    path = OUT / "clips" / f"{name}.r13.avi"
    try:
        download(clip_url(name), path)
        reader = cv2.VideoCapture(str(path))
        scale = SIZE[0] / reader.get(cv2.CAP_PROP_FRAME_WIDTH)
        length = int(reader.get(cv2.CAP_PROP_FRAME_COUNT)) or 9000
        boxes, wanted = plan(name, scale, random.Random(name), length)
        frames, jobs = defaultdict(list), []
        for number, (person, middle, _) in enumerate(wanted):
            rows = boxes[person]
            times = sorted(f for f in rows if middle - 45 <= f <= middle + 45)
            square = window([[scale * v for v in rows[f]] for f in times
                             if middle - 30 <= f <= middle + 30] or [[scale * v for v in rows[times[0]]]])
            at = np.linspace(middle - SECONDS * 15, middle + SECONDS * 15, FRAMES, endpoint=False).round().astype(int)
            jobs.append([None] * FRAMES)
            for k, frame in enumerate(at):
                frames[int(np.clip(frame, 0, length - 1))].append((number, k, square))
        position, last = 0, max(frames, default=-1)
        while position <= last:
            if not reader.grab():
                break
            if position in frames:
                image = cv2.resize(reader.retrieve()[1], SIZE, interpolation=cv2.INTER_AREA)
                for number, k, square in frames[position]:
                    jobs[number][k] = cv2.imencode(".jpg", cut(image, square), [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
            position += 1
        reader.release()
        keep = [n for n, pictures in enumerate(jobs) if all(p is not None for p in pictures)]
        blob = [p.tobytes() for n in keep for p in jobs[n]]
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".part.npz")
        np.savez(partial, data=np.frombuffer(b"".join(blob), np.uint8), sizes=np.array([len(b) for b in blob]),
                 answers=np.stack([wanted[n][2] for n in keep]) if keep else np.zeros((0, len(NAMES)), np.int8),
                 moments=np.array([wanted[n][:2] for n in keep]).reshape(-1, 2))
        partial.replace(target)
        return name, len(keep)
    except Exception as error:  # some listed clips were never published
        return name, f"{type(error).__name__}: {error}"
    finally:
        path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    chosen = choose(args.split)[:args.limit]
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    listed = [f"/annotation/DIVA-phase-2/MEVA/**/{n}.{k}.yml" for n in chosen for k in ("geom", "types")]
    subprocess.run(["git", "-C", str(REPO), "sparse-checkout", "add", "--stdin"], input="\n".join(listed), text=True,
                   check=True)
    (OUT / f"{args.split}.json").write_text(json.dumps(chosen, indent=1), encoding="utf-8")
    with ProcessPoolExecutor(args.workers) as pool:
        for number, (name, result) in enumerate(pool.map(one_clip, [(n, OUT / args.split / f"{n}.npz") for n in chosen]),
                                                start=1):
            print(f"[{number}/{len(chosen)}] {name}: {result}", flush=True)


if __name__ == "__main__":
    main()
