"""Build the 30-minute MEVA benchmark video and its ground truth.

Downloads six consecutive 5-minute clips of one MEVA camera (by default 2018-03-15, 14:50-15:20)
from the public MEVA bucket, joins them into one 1280x720 video, and extracts the
object hand-over activities (put down, pick up, steal, abandon) with the boxes of the
objects and of the people involved from the MEVA annotation repository.

  python scripts/fetch_meva_demo.py                  # bus.G331 (two bag thefts, one abandoned bag)
  python scripts/fetch_meva_demo.py --camera bus.G508 --start 15:30 --out data/datasets/meva_test

Needs git, ffmpeg and ffprobe on PATH and about 1 GB of disk. MEVA is released by
Kitware/IARPA under CC BY 4.0: https://mevadata.org
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
BUCKET = "https://mevadata-public-01.s3.amazonaws.com/drops-123-r13"
ANNOTATIONS = "https://gitlab.kitware.com/meva/meva-data-repo.git"
DATE, START = "2018-03-15", "14:50"
HANDOVERS = {"person_puts_down_object", "person_picks_up_object", "person_steals_object",
             "person_abandons_package", "person_carries_heavy_object"}
OUTPUT_SIZE = (1280, 720)

GEOM = re.compile(r"'g0': '(\d+) (\d+) (\d+) (\d+)'.*?'id1': (\d+).*?'ts0': (\d+)")
TYPES = re.compile(r"'cset3': \{'([A-Za-z_]+)': [\d.]+\}, 'id1': (\d+)")
ACT_NAME = re.compile(r"'act2': \{'([a-z_]+)'")
ACTOR = re.compile(r"\{'id1': (\d+), 'timespan': \[\{'tsr0': \[(\d+), (\d+)\]")


def clip_names(camera, date=DATE, start=START, count=6):
    """Names of ``count`` consecutive 5-minute clips."""
    hour, minute, second = map(int, (start + ":00").split(":")[:3])
    first = hour * 60 + minute
    times = [f"{m // 60:02d}-{m % 60:02d}-{second:02d}" for m in range(first, first + 5 * count + 1, 5)]
    return [f"{date}.{a}.{b}.{camera}" for a, b in zip(times, times[1:])]


def clip_url(name):
    date, _, end = name.split(".")[:3]
    return f"{BUCKET}/{date}/{end.split('-')[0]}/{name}.r13.avi"  # the folder is the clip's end hour


def download(url, path):
    if path.is_file() and path.stat().st_size > 0:
        return
    print(f"downloading {url}", flush=True)
    partial = path.with_suffix(".part")
    request = urllib.request.Request(url, headers={"User-Agent": "object-history-benchmark"})
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as stream:
        shutil.copyfileobj(response, stream, 1 << 20)
    partial.replace(path)


def fetch_annotations(repo, names):
    known = (repo / ".git").is_dir()
    if not known:
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", "--depth", "1", ANNOTATIONS, str(repo)],
                       check=True)
    patterns = [f"/annotation/DIVA-phase-2/MEVA/**/{name}.{kind}.yml"
                for name in names for kind in ("geom", "types", "activities")]
    subprocess.run(["git", "-C", str(repo), "sparse-checkout", *(["add"] if known else ["set", "--no-cone"]), *patterns], check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", "HEAD"], check=True, capture_output=True)


def frame_count(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                          "stream=nb_read_packets,width,height", "-of", "json", str(path)],
                         check=True, capture_output=True, text=True).stdout
    stream = json.loads(out)["streams"][0]
    return int(stream["nb_read_packets"]), int(stream["width"])


def join(clips, listing, output):
    listing.write_text("".join(f"file '{clip.name}'\n" for clip in clips), encoding="utf-8")
    if output.is_file():
        return
    print(f"joining {len(clips)} clips into {output}", flush=True)
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                    "-i", listing.name, "-vf", f"scale={OUTPUT_SIZE[0]}:{OUTPUT_SIZE[1]},fps=30", "-c:v", "libx264",
                    "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart",
                    str(output.resolve())], check=True, cwd=listing.parent)


def parse_clip(folder, name):
    found = list(folder.glob(f"annotation/DIVA-phase-2/MEVA/**/{name}.geom.yml"))
    if not found:
        return None
    geom = found[0]
    kinds = {}
    for line in geom.with_name(f"{name}.types.yml").open(encoding="utf-8"):
        match = TYPES.search(line)
        if match:
            kinds[int(match[2])] = match[1]
    tracks = defaultdict(dict)
    for line in geom.open(encoding="utf-8"):
        match = GEOM.search(line)
        if match:
            x1, y1, x2, y2, track, frame = map(int, match.groups())
            tracks[track][frame] = (x1, y1, x2, y2)
    activities = []
    for line in geom.with_name(f"{name}.activities.yml").open(encoding="utf-8"):
        activity = ACT_NAME.search(line)
        if activity and activity[1] in HANDOVERS:
            activities.append((activity[1], [tuple(map(int, a)) for a in ACTOR.findall(line)]))
    return kinds, tracks, activities


def ground_truth(camera, folder, clips):
    offset, events, clip_rows = 0, [], []
    fps = 30.0
    for clip in clips:
        frames, width = frame_count(clip)
        scale = OUTPUT_SIZE[0] / width
        name = clip.name.replace(".r13.avi", "")
        clip_rows.append({"name": name, "offset_frames": offset, "frames": frames, "width": width})
        parsed = parse_clip(folder, name)
        if parsed is None:
            print(f"no annotation for {name}", file=sys.stderr)
            offset += frames
            continue
        kinds, tracks, activities = parsed

        def box(track, frame):
            boxes = tracks.get(track, {})
            if not boxes:
                return None
            nearest = min(boxes, key=lambda f: abs(f - frame))
            return [round(v * scale, 1) for v in boxes[nearest]]

        for activity, actors in activities:
            start = min(s for _, s, _ in actors)
            end = max(e for _, _, e in actors)
            row = {"activity": activity, "clip": name, "start": round((offset + start) / fps, 2),
                   "end": round((offset + end) / fps, 2), "objects": [], "people": []}
            for track, first, last in actors:
                if kinds.get(track) == "person":
                    span = range(max(0, start - 180), end + 181, 5)  # +-6 s around the activity
                    row["people"].append({"id": track, "boxes": [[round((offset + f) / fps, 2), *box(track, f)]
                                                                 for f in span if box(track, f)]})
                else:
                    row["objects"].append({"id": track, "type": kinds.get(track), "box_start": box(track, first),
                                           "box_end": box(track, last)})
            events.append(row)
        offset += frames
    events.sort(key=lambda e: e["start"])
    return {"camera": camera, "fps": fps, "size": list(OUTPUT_SIZE), "clips": clip_rows, "events": events}


def people_truth(camera, folder, clip_rows, every_seconds=1.0, fps=30.0):
    """Every annotated person box on a 1-sample-per-second grid of the joined video.

    MEVA track ids restart in every 5-minute clip, so ids are written as "<clip>:<id>".
    MEVA annotates the people taking part in annotated activities, not every bystander.
    """
    samples = {}
    for number, clip in enumerate(clip_rows):
        parsed = parse_clip(folder, clip["name"])
        if parsed is None:
            continue
        kinds, tracks, _ = parsed
        step = round(every_seconds * fps)
        first = -(-clip["offset_frames"] // step) * step  # first grid frame inside this clip
        for frame in range(first, clip["offset_frames"] + clip["frames"], step):
            local = frame - clip["offset_frames"]
            # The joined video was resampled from the clips' 30 fps; scale boxes like the video.
            scale = OUTPUT_SIZE[0] / clip.get("width", 1920)
            rows = [[f"{number}:{track}", *[round(v * scale, 1) for v in boxes[local]]]
                    for track, boxes in tracks.items() if kinds.get(track) == "person" and local in boxes]
            if rows:
                samples[f"{frame / fps:.2f}"] = rows
    return {"camera": camera, "every_seconds": every_seconds, "samples": samples}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", default="bus.G331")
    parser.add_argument("--date", default=DATE)
    parser.add_argument("--start", default=START, help="start of the first clip as in its file name, such as 15:30 or 15:55:03")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "datasets" / "meva_demo")
    parser.add_argument("--force", action="store_true", help="Rebuild even if the video and ground truth exist.")
    args = parser.parse_args(argv)
    for tool in ("git", "ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            parser.error(f"{tool} is not on PATH")
    video = args.out / f"meva_{args.camera}.30min.mp4"
    truth_path = args.out / f"gt_{args.camera}.json"
    people_path = args.out / f"gt_people_{args.camera}.json"
    repo = args.out / "meva-data-repo"
    if video.is_file() and truth_path.is_file() and not args.force:
        if not people_path.is_file():
            fetch_annotations(repo, clip_names(args.camera, args.date, args.start))
            clip_rows = json.loads(truth_path.read_text(encoding="utf-8"))["clips"]
            people_path.write_text(json.dumps(people_truth(args.camera, repo, clip_rows)), encoding="utf-8")
            print(f"person tracks: {people_path}")
        print(f"already built: {video} and {truth_path} (use --force to rebuild)")
        return 0
    clips_dir = args.out / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    names = clip_names(args.camera, args.date, args.start)
    clips = []
    for name in names:
        path = clips_dir / f"{name}.r13.avi"
        download(clip_url(name), path)
        clips.append(path)
    join(clips, clips_dir / f"{args.camera}.txt", video)
    fetch_annotations(repo, names)
    truth = ground_truth(args.camera, repo, clips)
    truth["video"] = video.name
    truth_path.write_text(json.dumps(truth, indent=1), encoding="utf-8")
    people_path.write_text(json.dumps(people_truth(args.camera, repo, truth["clips"])), encoding="utf-8")
    print(f"video: {video}\nground truth: {truth_path} ({len(truth['events'])} hand-over activities)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
