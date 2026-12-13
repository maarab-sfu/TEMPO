"""Download the CHIRLA videos and identity labels (9 GB).

    python scripts/fetch_chirla.py

CHIRLA: Dominguez-Dager et al., arXiv:2502.06681, CC BY 4.0. Accept its terms first at
https://huggingface.co/datasets/bdager/CHIRLA and log in with ``hf auth login``.
Colons in the file names are replaced by dashes, because Windows does not allow them.
"""
import argparse
from pathlib import Path
import shutil

from huggingface_hub import HfFileSystem

ROOT = Path(__file__).resolve().parents[1]
REPO = "datasets/bdager/CHIRLA"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "datasets" / "chirla")
    args = parser.parse_args()
    remote = HfFileSystem()
    for folder in ("annotations", "benchmark/tracking", "videos"):
        files = remote.find(f"{REPO}/{folder}", detail=True)
        for number, (name, info) in enumerate(sorted(files.items()), start=1):
            if not name.endswith((".json", ".avi", ".mp4")):
                continue
            target = args.out / name[len(REPO) + 1:].replace(":", "-")
            if target.is_file() and target.stat().st_size == info["size"]:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".part")
            with remote.open(name, "rb", block_size=1 << 24) as source, partial.open("wb") as stream:
                shutil.copyfileobj(source, stream, 1 << 24)
            if partial.stat().st_size != info["size"]:
                raise OSError(f"{name}: incomplete download")
            partial.replace(target)
            if folder == "videos" or number % 20 == 0:
                print(f"{folder} {number}/{len(files)}", flush=True)


if __name__ == "__main__":
    main()
