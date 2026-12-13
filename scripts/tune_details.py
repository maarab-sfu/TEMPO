"""When should visual details count? Try both rules on the development videos only.

    python scripts/tune_details.py

Needs the scans, fingerprints and details that ``eval_chirla.py run --split train`` and the bus video left on
disk; no model runs. To be quick, boxes are compared twice a second instead of on every frame.
Rule for choosing, fixed before any result: the highest IDF1 with nobody mixed up on the bus video and at most
5% of returns given to the wrong person.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import eval_chirla as chirla  # noqa: E402
import eval_identity as bus  # noqa: E402
from src.object_history import video as videos  # noqa: E402
from src.object_history.scan import run_scan  # noqa: E402
from src.video_memory import build  # noqa: E402
from src.video_memory.identity import IdentityConfig  # noqa: E402
from src.video_memory.people import assign_identities, link_pieces, recognise_glimpses  # noqa: E402

BUS = build.DEFAULT_CACHE / "f998fdb0a0e9-cef5d9fc24"
WRONG = 5.0  # percent of returns


def settings():
    yield "details always (before)", IdentityConfig(**chirla.ALWAYS)
    yield "no details", None
    for sure in (0.74, 0.80, 0.85, 2.0):
        for clear in (0.1, 0.2, 0.3, 0.4):
            for rival in (-1.0, 0.0, 0.03, 0.06, 0.1, 0.15):  # -1: rivals do not matter
                yield (f"sure {sure:.2f} clear {clear:.1f} rival {rival:.2f}",
                       IdentityConfig(sure_similarity=sure, clear_look=clear, rival=rival))


def load(path, folder):
    """Everything the identity step reads, from the cache."""
    def missing(*_):
        raise RuntimeError(f"{folder} is not complete: build it first")

    config, info = build.MemoryConfig(), videos.probe(path)
    models = build.Models(missing, missing, missing, missing)
    wanted = config.scan_config()
    scan = run_scan(info.path, folder / f"scan-{build._hash(wanted.key())}", wanted, missing, lambda *a: None)
    vectors = build._fingerprints(scan, info, folder, config, models, lambda *a: None)
    tracks, glimpses = link_pieces(scan, vectors, config.link)
    return info, scan, tracks, glimpses, build._looks(scan, info, folder, config, tracks, models, lambda *a: None)


def identities(scan, tracks, glimpses, looks, config):
    assign_identities(tracks, scan.size, config, looks if config else None)
    return tracks + recognise_glimpses(tracks, glimpses, scan.size, config)


def one_video(job):
    """{setting: (sequence, matched, extra and missed boxes, returns)}"""
    sequence, name = job
    info, scan, tracks, glimpses, looks = load(chirla.DATA / "videos" / sequence / f"{name}.avi",
                                               chirla.OUT / "memory" / f"{sequence}_{name}")
    truth, length = chirla.read_truth(sequence, name)
    tool = chirla.metrics()["Identity"]
    scale = (info.width / scan.size[0], info.height / scan.size[1])
    frame_of = {s.index: s.frame for s in scan.samples}
    out = {}
    for label, config in settings():
        found = {}
        for frame, identity, x, y, w, h, _ in chirla.mot_rows(identities(scan, tracks, glimpses, looks, config),
                                                             frame_of, scale):
            ids, boxes = found.setdefault(frame, ([], []))
            ids.append(identity)
            boxes.append((x, y, x + w, y + h))
        found = {f: (chirla.np.array(i), chirla.np.array(b)) for f, (i, b) in found.items()}
        frames = range(1, length + 1, chirla.RETURN_STEP)
        small = [{n: side[f] for n, f in enumerate(frames, start=1) if f in side} for side in (truth, found)]
        row = tool.eval_sequence(chirla.trackeval_input(*small, len(frames)))
        out[label] = (sequence, [float(row[k]) for k in ("IDTP", "IDFP", "IDFN")], chirla.returns(truth, found, length))
    return out


def bus_video():
    """{setting: result of eval_identity}"""
    memory = json.loads((BUS / "memory.json").read_text(encoding="utf-8"))
    labels = json.loads(bus.LABELS.read_text(encoding="utf-8"))["people"]
    _, scan, tracks, glimpses, looks = load(memory["video"], BUS)
    return {label: bus.evaluate([{"identity": t.identity, "track": [[round(o.t, 2), *o.box] for o in t.observations]}
                                 for t in identities(scan, tracks, glimpses, looks, config)], labels)
            for label, config in settings()}


def idf1(rows):
    tp, fp, fn = map(sum, zip(*(r[1] for r in rows)))
    return 100 * tp / (tp + 0.5 * (fp + fn))


def main():
    with ProcessPoolExecutor(8) as pool:
        videos_done = list(pool.map(one_video, chirla.names("train")))
    people, table = bus_video(), []
    for label, _ in settings():
        rows = [v[label] for v in videos_done]
        back = sum((r[2] for r in rows), Counter())
        table.append({"setting": label, "IDF1": idf1(rows),
                      **{s: idf1([r for r in rows if r[0] == s]) for s in sorted(chirla.TRAIN)},
                      **{k: 100 * back[k] / sum(back.values()) for k in ("same", "wrong", "new")},
                      "bus_mixed": people[label]["people_mixed_with_somebody"],
                      "bus_main": 100 * people[label]["share_under_main_identity"],
                      "bus_parts": people[label]["identities_per_person"]})
    (chirla.OUT / "tune_details.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    print("".join(k.rjust(36 if k == "setting" else 10) for k in table[0]))
    for row in sorted(table, key=lambda r: -r["IDF1"]):
        print("".join(f"{v:10.1f}" if not isinstance(v, str) else v.rjust(36) for v in row.values()))
    allowed = [r for r in table if not r["bus_mixed"] and r["wrong"] <= WRONG]
    print("chosen:", max(allowed, key=lambda r: r["IDF1"])["setting"])


if __name__ == "__main__":
    main()
