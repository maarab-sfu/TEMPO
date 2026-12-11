"""Download a small subset of Video-MME (long videos) without fetching whole 5 GB zips.

Video-MME (Fu et al., CVPR 2025, https://video-mme.github.io) ships its videos in 20 zip
chunks on Hugging Face (lmms-eval/Video-MME). This script reads each zip's directory with
HTTP range requests and extracts only the selected videos.

    python scripts/fetch_videomme.py --count 6 --per-domain 1
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import random
import shutil
import zipfile

import requests

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://huggingface.co/datasets/lmms-eval/Video-MME/resolve/main"
OUT = ROOT / "data" / "benchmarks" / "videomme"


class RangeFile(io.RawIOBase):
    """A read-only, seekable view of a remote file using HTTP range requests."""

    def __init__(self, url, session):
        self.session = session
        response = session.head(url, allow_redirects=True, timeout=60)
        response.raise_for_status()
        self.url = response.url  # the resolved CDN address
        self.size = int(response.headers["Content-Length"])
        self.position = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = max(0, base + offset)
        return self.position

    def read(self, size=-1):
        if size is None or size < 0:
            size = self.size - self.position
        if size == 0 or self.position >= self.size:
            return b""
        end = min(self.size, self.position + size) - 1
        response = self.session.get(self.url, headers={"Range": f"bytes={self.position}-{end}"}, timeout=120)
        response.raise_for_status()
        data = response.content
        self.position += len(data)
        return data

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


def chunk_listing(session, cache):
    """{video file stem: chunk number} for all 20 chunks (cached in listing.json)."""
    if cache.is_file():
        return json.loads(cache.read_text(encoding="utf-8"))
    listing = {}
    for number in range(1, 21):
        remote = RangeFile(f"{REPO}/videos_chunked_{number:02d}.zip", session)
        with zipfile.ZipFile(remote) as archive:
            for info in archive.infolist():
                name = Path(info.filename)
                if name.suffix.lower() in {".mp4", ".mkv", ".webm"}:
                    listing[name.stem] = {"chunk": number, "member": info.filename, "bytes": info.file_size}
        print(f"chunk {number:02d}: {len(listing)} videos listed so far")
    cache.write_text(json.dumps(listing, indent=1), encoding="utf-8")
    return listing


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--count", type=int, default=6, help="number of long videos")
    parser.add_argument("--max-mb", type=float, default=700, help="skip videos larger than this")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    import pandas as pd

    args.out.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    questions = args.out / "test.parquet"
    if not questions.is_file():
        with session.get(f"{REPO}/videomme/test-00000-of-00001.parquet", timeout=120) as response:
            response.raise_for_status()
            questions.write_bytes(response.content)
    table = pd.read_parquet(questions)
    listing = chunk_listing(session, args.out / "listing.json")

    long = table[table.duration == "long"]
    videos = long.drop_duplicates("videoID")[["video_id", "videoID", "domain", "sub_category"]]
    videos = videos[videos.videoID.isin(listing)]
    videos = videos[[listing[v]["bytes"] <= args.max_mb * 1e6 for v in videos.videoID]]
    # One video per domain in turn, so the subset spans film, sports, knowledge, etc.
    rng = random.Random(args.seed)
    by_domain = {d: rows.sample(frac=1, random_state=args.seed).to_dict("records")
                 for d, rows in videos.groupby("domain")}
    chosen, order = [], sorted(by_domain)
    rng.shuffle(order)
    while len(chosen) < args.count and any(by_domain.values()):
        for domain in order:
            if by_domain[domain] and len(chosen) < args.count:
                chosen.append(by_domain[domain].pop())

    folder = args.out / "videos"
    folder.mkdir(exist_ok=True)
    rows = []
    for item in chosen:
        entry = listing[item["videoID"]]
        target = folder / Path(entry["member"]).name
        if not target.is_file():
            print(f"fetching {item['videoID']} ({entry['bytes'] / 1e6:.0f} MB) from chunk {entry['chunk']}")
            remote = RangeFile(f"{REPO}/videos_chunked_{entry['chunk']:02d}.zip", session)
            with zipfile.ZipFile(remote) as archive, archive.open(entry["member"]) as source:
                partial = target.with_suffix(target.suffix + ".part")
                with partial.open("wb") as sink:
                    shutil.copyfileobj(source, sink, length=8 << 20)
                partial.replace(target)
        for question in long[long.videoID == item["videoID"]].to_dict("records"):
            rows.append({**{k: question[k] for k in ("video_id", "videoID", "domain", "sub_category", "question_id",
                                                     "task_type", "question", "answer")},
                         "options": list(question["options"]), "video": str(target.relative_to(ROOT))})
    (args.out / "subset.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"{len(chosen)} videos, {len(rows)} questions -> {args.out / 'subset.json'}")


if __name__ == "__main__":
    main()
