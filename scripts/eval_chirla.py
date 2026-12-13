"""Who is who on CHIRLA: run the system, then score it and other trackers the same way.

    python scripts/fetch_chirla.py
    python scripts/eval_chirla.py run                     # 8 test sequences, 56 videos
    python scripts/eval_chirla.py score                   # every method found in outputs/chirla/tracks
    python scripts/eval_chirla.py run --split train       # the two sequences for checking the scripts

A method is a folder ``outputs/chirla/tracks/<method>/`` with one MOTChallenge file per video
(frame, id, left, top, width, height, score). Rules: docs/evaluation_protocol.md.
Scoring uses TrackEval: pip install --no-deps git+https://github.com/JonathonLuiten/TrackEval.git
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

DATA = ROOT / "data" / "datasets" / "chirla"
OUT = ROOT / "outputs" / "chirla"
TRAIN = {"seq_004", "seq_026"}
# full: the system tested in the report. doubtful: the system since 2026-12-13, details only in doubtful cases.
# no_glimpses: the system before 2026-12-12.
VARIANTS = ("full", "no_glimpses", "no_details", "no_joining", "doubtful")
ALWAYS = {"sure_similarity": 2.0, "clear_look": 0.0}  # visual details count in every comparison, as in the report
MAX_GAP = 2.1        # seconds; the system looks once per second, boxes in between are interpolated
AWAY = 5.0           # seconds out of view that make a comeback a "return"
FPS = 30
RETURN_STEP = 15     # frames between the checks used for returns


def names(split):
    """[(sequence, video name)] of one split."""
    found = sorted((p.parent.name, p.stem) for p in (DATA / "annotations").glob("seq_*/*.json"))
    return [(s, n) for s, n in found if (s in TRAIN) == (split == "train")]


# -- running the system ------------------------------------------------------------------

def mot_rows(tracks, frame_of, scale):
    """Sightings once a second -> a box for every frame, each identity once per frame.

    Boxes are interpolated between sightings of one person at most ``MAX_GAP`` apart, also across pieces.
    ``frame_of`` maps a sample position to its frame number, counted from 0.
    """
    def area(box):
        return (box[2] - box[0]) * (box[3] - box[1])

    people, out = defaultdict(dict), []
    for track in tracks:
        for o in track.observations:
            known = people[track.identity].get(o.position)
            if known is None or area(o.box) > area(known.box):
                people[track.identity][o.position] = o
    for identity, sightings in people.items():
        rows = [sightings[k] for k in sorted(sightings)]
        dense = [(frame_of[rows[0].position], rows[0].box, rows[0].score)]
        for a, b in zip(rows, rows[1:]):
            start, end = frame_of[a.position], frame_of[b.position]
            if b.t - a.t > MAX_GAP:
                dense.append((end, b.box, b.score))
                continue
            for frame in range(start + 1, end + 1):
                w = (frame - start) / (end - start)
                dense.append((frame, tuple((1 - w) * p + w * q for p, q in zip(a.box, b.box)),
                              (1 - w) * a.score + w * b.score))
        out += [(frame + 1, identity, box[0] * scale[0], box[1] * scale[1], (box[2] - box[0]) * scale[0],
                 (box[3] - box[1]) * scale[1], score) for frame, box, score in dense]
    return sorted(out)


def write_mot(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    partial.write_text("".join("%d,%d,%.2f,%.2f,%.2f,%.2f,%.3f\n" % r for r in rows), encoding="utf-8")
    partial.replace(path)


def run(chosen):
    from src.object_history import video as videos
    from src.object_history.scan import run_scan
    from src.video_memory import build
    from src.video_memory.identity import IdentityConfig
    from src.video_memory.people import assign_identities, link_pieces, recognise_glimpses

    models, config = build.Models(), build.MemoryConfig()

    def quiet(*args):
        """The per-stage progress is not needed here: one line per video is printed below."""

    for number, (sequence, name) in enumerate(chosen, start=1):
        targets = {v: OUT / "tracks" / v / f"{sequence}_{name}.txt" for v in VARIANTS}
        if all(p.is_file() for p in targets.values()):
            continue
        started = time.perf_counter()
        info = videos.probe(DATA / "videos" / sequence / f"{name}.avi")
        folder = OUT / "memory" / f"{sequence}_{name}"
        folder.mkdir(parents=True, exist_ok=True)
        settings = config.scan_config()
        scan = run_scan(info.path, folder / f"scan-{build._hash(settings.key())}", settings,
                        lambda: models.get("segmenter"), quiet)
        vectors = build._fingerprints(scan, info, folder, config, models, quiet)
        tracks, glimpses = link_pieces(scan, vectors, config.link)
        looks = build._looks(scan, info, folder, config, tracks, models, quiet) if tracks else {}
        scale = (info.width / scan.size[0], info.height / scan.size[1])
        frame_of = {s.index: s.frame for s in scan.samples}
        for variant, target in targets.items():
            rules = config.identity if variant == "doubtful" else IdentityConfig(**ALWAYS)
            if variant == "no_joining":
                for track in tracks:
                    track.identity = track.id
            elif tracks:
                assign_identities(tracks, scan.size, rules, None if variant == "no_details" else looks)
            extra = (recognise_glimpses(tracks, glimpses, scan.size, rules)
                     if variant in ("full", "no_details", "doubtful") else [])
            write_mot(target, mot_rows(tracks + extra, frame_of, scale))
        seconds = time.perf_counter() - started
        print(f"[{number}/{len(chosen)}] {sequence} {name}: {info.duration:.0f} s of video in {seconds:.0f} s, "
              f"{len(tracks)} pieces", flush=True)
        with (OUT / "timings.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"video": f"{sequence}_{name}", "duration": info.duration, "seconds": seconds})
                         + "\n")


# -- scoring -----------------------------------------------------------------------------

def read_truth(sequence, name):
    """{frame: (ids, boxes x1 y1 x2 y2)} and the number of frames."""
    data = json.loads((DATA / "annotations" / sequence / f"{name}.json").read_text(encoding="utf-8"))
    frames = {int(f): (np.array([r["id"] for r in rows], int), np.array([r["BboxP"] for r in rows], float).reshape(-1, 4))
              for f, rows in data.items()}
    return frames, max(frames)


def read_tracks(path):
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return {}
    table = np.array([line.split(",")[:6] for line in text.splitlines()], float)
    table[:, 4:] += table[:, 2:4]
    table = table[np.argsort(table[:, 0], kind="stable")]
    frames, starts = np.unique(table[:, 0].astype(int), return_index=True)
    return {int(f): (part[:, 1].astype(int), part[:, 2:]) for f, part in zip(frames, np.split(table, starts[1:]))}


def overlaps(a, b):
    """Intersection over union of every box of ``a`` with every box of ``b``."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    top, low = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.clip(low - top, 0, None).prod(axis=2)
    first, second = (a[:, 2:] - a[:, :2]).prod(axis=1), (b[:, 2:] - b[:, :2]).prod(axis=1)
    return shared / np.maximum(first[:, None] + second[None] - shared, 1e-9)


NOTHING = (np.zeros(0, int), np.zeros((0, 4)))


def trackeval_input(truth, found, length):
    """The dictionary the TrackEval metrics read."""
    rows = [(*truth.get(f, NOTHING), *found.get(f, NOTHING)) for f in range(1, length + 1)]
    true_ids = {i: n for n, i in enumerate(sorted({i for r in rows for i in r[0].tolist()}))}
    found_ids = {i: n for n, i in enumerate(sorted({i for r in rows for i in r[2].tolist()}))}
    return {
        "num_timesteps": length, "num_gt_ids": len(true_ids), "num_tracker_ids": len(found_ids),
        "num_gt_dets": sum(len(r[0]) for r in rows), "num_tracker_dets": sum(len(r[2]) for r in rows),
        "gt_ids": [np.array([true_ids[i] for i in r[0].tolist()], int) for r in rows],
        "tracker_ids": [np.array([found_ids[i] for i in r[2].tolist()], int) for r in rows],
        "similarity_scores": [overlaps(r[1], r[3]) for r in rows],
    }


def returns(truth, found, length):
    """What happens when somebody comes back after ``AWAY`` seconds: Counter of same / wrong / new / missed.

    same: the identity they had when last in view. wrong: an identity that mostly followed somebody else.
    new: another identity of their own. missed: not tracked after the return, or not before it.
    """
    matched, seen, owners = defaultdict(dict), defaultdict(list), defaultdict(Counter)
    for frame, (ids, _) in truth.items():
        for i in ids.tolist():
            seen[i].append(frame)
    for frame in range(1, length + 1, RETURN_STEP):
        (ids, boxes), (other, others) = truth.get(frame, NOTHING), found.get(frame, NOTHING)
        table = overlaps(boxes, others)
        for r, c in zip(*linear_sum_assignment(-table)):
            if table[r, c] >= 0.5:
                matched[int(ids[r])][frame] = int(other[c])
                owners[int(other[c])][int(ids[r])] += 1
    out = Counter()
    for person, frames in seen.items():
        frames = sorted(frames)
        stays, start = [], frames[0]
        for a, b in zip(frames, frames[1:]):
            if b - a > AWAY * FPS:
                stays.append((start, a))
                start = b
        stays.append((start, frames[-1]))
        labels = []
        for start, end in stays:
            votes = Counter(i for f, i in matched[person].items() if start <= f <= end)
            labels.append(votes.most_common(1)[0][0] if votes else None)
        for before, after in zip(labels, labels[1:]):
            if before is None or after is None:
                out["missed"] += 1
            elif owners[after].most_common(1)[0][0] != person:
                out["wrong"] += 1
            else:
                out["same" if before == after else "new"] += 1
    return out


def metrics():
    for old, kind in (("float", float), ("int", int), ("bool", bool)):
        if old not in np.__dict__:  # TrackEval was written before NumPy 1.24 removed these names
            setattr(np, old, kind)
    import trackeval
    return {"HOTA": trackeval.metrics.HOTA(), "CLEAR": trackeval.metrics.CLEAR({"PRINT_CONFIG": False}),
            "Identity": trackeval.metrics.Identity({"PRINT_CONFIG": False})}


def combine(tools, per_video):
    """Totals over some videos, in percent."""
    total = {n: tool.combine_sequences({str(k): v[n] for k, v in enumerate(per_video)}) for n, tool in tools.items()}
    back = sum((Counter(v["returns"]) for v in per_video), Counter())
    count = sum(back.values())
    return {"IDF1": 100 * float(total["Identity"]["IDF1"]), "IDP": 100 * float(total["Identity"]["IDP"]),
            "IDR": 100 * float(total["Identity"]["IDR"]), "MOTA": 100 * float(total["CLEAR"]["MOTA"]),
            "HOTA": 100 * float(np.mean(total["HOTA"]["HOTA"])), "AssA": 100 * float(np.mean(total["HOTA"]["AssA"])),
            "DetA": 100 * float(np.mean(total["HOTA"]["DetA"])), "IDSW": int(total["CLEAR"]["IDSW"]),
            "FN": int(total["CLEAR"]["CLR_FN"]), "FP": int(total["CLEAR"]["CLR_FP"]), "returns": count,
            **{f"returns_{k}": 100 * back[k] / max(count, 1) for k in ("same", "wrong", "new", "missed")}}


def resample(rows, groups, picks):
    """IDF1 and share of correct returns for each bootstrap draw of whole sequences."""
    sums = {}
    for sequence, members in groups.items():
        back = sum((Counter(rows[k]["returns"]) for k in members), Counter())
        sums[sequence] = np.array([*(sum(float(rows[k]["Identity"][f]) for k in members)
                                     for f in ("IDTP", "IDFP", "IDFN")), back["same"], sum(back.values())])
    out = []
    for pick in picks:
        tp, fp, fn, same, count = sum(sums[s] for s in pick)
        out.append((100 * tp / max(tp + 0.5 * (fp + fn), 1), 100 * same / max(count, 1)))
    return np.array(out)


def score(chosen, methods, draws=2000):
    tools, complete = metrics(), []
    for method in methods:
        missing = sum(not (OUT / "tracks" / method / f"{s}_{n}.txt").is_file() for s, n in chosen)
        if missing:
            print(f"{method}: {missing} videos missing, skipped")
        else:
            complete.append(method)
    rows = {m: [] for m in complete}
    for sequence, name in chosen:
        truth, length = read_truth(sequence, name)
        for method in complete:
            found = read_tracks(OUT / "tracks" / method / f"{sequence}_{name}.txt")
            data = trackeval_input(truth, found, length)
            row = {n: tool.eval_sequence(data) for n, tool in tools.items()}
            rows[method].append({**row, "returns": returns(truth, found, length)})
        print(f"scored {sequence} {name}", flush=True)
    sequences = sorted({s for s, _ in chosen})
    groups = {s: [k for k, (q, _) in enumerate(chosen) if q == s] for s in sequences}
    rng = np.random.default_rng(0)
    picks = [list(rng.choice(sequences, len(sequences))) for _ in range(draws)]
    samples = {m: resample(rows[m], groups, picks) for m in complete}
    results = {}
    for method in complete:
        low, high = np.percentile(samples[method], [2.5, 97.5], axis=0)
        results[method] = {"all": combine(tools, rows[method]),
                           "sequences": {s: combine(tools, [rows[method][k] for k in groups[s]]) for s in sequences},
                           "IDF1_95": [low[0], high[0]], "returns_same_95": [low[1], high[1]]}
        if "full" in samples and method != "full":
            low, high = np.percentile(samples["full"] - samples[method], [2.5, 97.5], axis=0)
            results[method]["full_minus_this_95"] = {"IDF1": [low[0], high[0]], "returns_same": [low[1], high[1]]}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("run", "score"))
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--only", help="part of a video name, for a quick check")
    args = parser.parse_args()
    chosen = [(s, n) for s, n in names(args.split) if not args.only or args.only in f"{s}_{n}"]
    if args.action == "run":
        run(chosen)
        return
    results = score(chosen, sorted(p.name for p in (OUT / "tracks").iterdir()))
    target = OUT / f"scores_{args.split}{'_' + args.only if args.only else ''}.json"
    target.write_text(json.dumps(results, indent=1), encoding="utf-8")
    keys = ("IDF1", "HOTA", "AssA", "DetA", "MOTA", "IDSW", "returns", "returns_same", "returns_wrong",
            "returns_new", "returns_missed")
    print("method".ljust(16) + "".join(k.replace("returns_", "back_").rjust(12) for k in keys))
    for method, row in results.items():
        print(method.ljust(16) + "".join(f"{row['all'][k]:12.1f}" for k in keys))


if __name__ == "__main__":
    main()
