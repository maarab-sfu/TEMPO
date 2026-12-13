"""The comparison tracker for scripts/eval_chirla.py: BoT-SORT with appearance matching on every frame.

    pip install ultralytics                                  # AGPL-3.0, used for this comparison only
    python scripts/eval_chirla_botsort.py --detector yolo11n  # the detector of the published results
    python scripts/eval_chirla_botsort.py --detector yolo11x  # a stronger one

Default settings of ultralytics, except that appearance matching is switched on and the correction for camera
movement is off: the cameras are fixed, and it takes most of the time.
BoT-SORT: Aharon et al., arXiv:2206.14651.
"""
import argparse
from pathlib import Path
import random
import time

import yaml

from eval_chirla import DATA, OUT, names, write_mot


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detector", default="yolo11n")
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    import ultralytics
    from ultralytics import YOLO

    folder = OUT / "botsort"
    folder.mkdir(parents=True, exist_ok=True)
    default = Path(ultralytics.__file__).parent / "cfg" / "trackers" / "botsort.yaml"
    settings = {**yaml.safe_load(default.read_text(encoding="utf-8")), "with_reid": True, "gmc_method": "none"}
    tracker = folder / "botsort_reid.yaml"
    tracker.write_text(yaml.safe_dump(settings), encoding="utf-8")
    chosen = [(s, n) for s, n in names(args.split) if args.only in f"{s}_{n}"]
    random.shuffle(chosen)  # several copies can run side by side: each skips what another has finished
    for number, (sequence, name) in enumerate(chosen, start=1):
        target = OUT / "tracks" / f"botsort_{args.detector}" / f"{sequence}_{name}.txt"
        if target.is_file():
            continue
        started, rows = time.perf_counter(), []
        model = YOLO(str(folder / f"{args.detector}.pt"))  # a fresh model, so that no track is carried over
        stream = model.track(source=str(DATA / "videos" / sequence / f"{name}.avi"), stream=True, classes=[0],
                             tracker=str(tracker), verbose=False, device=0)
        for frame, result in enumerate(stream, start=1):
            if result.boxes is None or result.boxes.id is None:
                continue
            for (x1, y1, x2, y2), who, score in zip(result.boxes.xyxy.tolist(), result.boxes.id.int().tolist(),
                                                    result.boxes.conf.tolist()):
                rows.append((frame, who, x1, y1, x2 - x1, y2 - y1, score))
        write_mot(target, rows)
        print(f"[{number}/{len(chosen)}] {sequence} {name}: {time.perf_counter() - started:.0f} s, "
              f"{len({r[1] for r in rows})} identities", flush=True)


if __name__ == "__main__":
    main()
