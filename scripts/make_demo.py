"""Save TEMPO's answers to the questions of the recorded demo, with the boxes to draw over the video.

    python scripts/fetch_meva_demo.py                      # the video, once
    python scripts/make_demo.py --out outputs/demo         # answers.json, bus.mp4 and poster.jpg

The demo page (maarab-sfu.github.io/projects/tempo/demo/) plays these files; nothing is computed there. The answers are
stored as they come. ``note`` is what a person found when checking them against the video.
Video: MEVA camera bus.G331, Kitware Inc. and IARPA, CC BY 4.0, arXiv:2012.00914.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VIDEO = ROOT / "data/datasets/meva_demo/meva_bus.G331.30min.mp4"
QUESTIONS = [
    {"group": "Follow one person", "kind": "person", "seek": 764,
     "q": "When does the man in the black jacket, black cap and blue jeans leave?"},
    {"group": "Follow one person", "kind": "person", "seek": 764, "q": "Does he come back?"},
    {"group": "Follow one person", "kind": "person", "seek": 750, "q": "Is he there at 12:30?"},
    {"group": "Follow one person", "kind": "person", "seek": 31, "q": "What does he do?",
     "note": "The times come from tracking. A 3B model wrote the descriptions, and some are wrong: at 5:40 and 9:02 he is "
             "sitting, but no phone is visible."},
    # Chosen from MEVA's labels before any answer was seen; all of them are shown.
    {"group": "Name a short action", "kind": "person", "seek": 157, "q": "What does he do at 2:40?",
     "note": "Right: he takes a newspaper from the rack."},
    {"group": "Name a short action", "kind": "person", "seek": 292, "q": "What does he do at 4:56?",
     "note": "Right: he sits down on the bench."},
    {"group": "Name a short action", "kind": "person", "seek": 768, "q": "What does he do at 12:52?",
     "note": "The first line is right. The description below it is not: he does not sit down again, and the newspaper "
             "belongs to the man behind him."},
    {"group": "Name a short action", "kind": "person", "seek": 1208, "new": True,
     "q": "What does the person in black with red and white striped track pants do at 20:11?",
     "note": "Sitting down is right. TEMPO does not say that they first put a bag on the bench, and the book is a phone."},
    {"group": "Find somebody else", "kind": "person", "seek": 1211, "new": True,
     "q": "How long is the person in black with red and white striped track pants there?"},
    {"group": "Find somebody else", "kind": "person", "seek": 900, "new": True,
     "q": "Is the person in black with red and white striped track pants there at 15:00?"},
    {"group": "Trace a bag", "kind": "object", "seek": 143, "q": "Who picked up the bag at 2:28?",
     "note": "The pickup is right. TEMPO then follows the person across the room, and by 3:08 its box no longer fits "
             "them."},
    {"group": "Trace a bag", "kind": "object", "seek": 411, "q": "Who took the bag at 6:55?",
     "note": "This is a scenario played by actors for the MEVA dataset."},
    {"group": "Trace a bag", "kind": "object", "seek": 1685, "q": "Who left this bag at 28:09? Is it still there?"},
    {"group": "See it fail", "kind": "person", "seek": 1417, "new": True,
     "q": "When does the man in the black t-shirt with sunglasses on his head first appear?",
     "note": "This answer is wrong. TEMPO followed a man who wears his sunglasses over his eyes. The man in the question "
             "is another person."},
]


def short(box, size):
    """x, y, width, height in thousandths of the picture."""
    x1, y1, x2, y2 = box
    return [round(1000 * v) for v in (x1 / size[0], y1 / size[1], (x2 - x1) / size[0], (y2 - y1) / size[1])]


def person_boxes(memory, result, size):
    from src.video_memory.ask import pieces_of

    index = next(i for i, p in enumerate(memory.people) if p["id"] == result["person"]["id"])
    rows = {row[0]: row[1:5] for i in pieces_of(memory, index) for row in memory.people[i]["track"]}
    return [{"label": "Followed person", "rows": [[round(t, 1), *short(rows[t], size)] for t in sorted(rows)]}]


def object_boxes(result, size):
    stay = result["instance"]
    box = short(stay["summary"]["box"], size)
    start, end = stay["summary"]["first_seen"], stay["summary"]["last_seen"]
    out = [{"label": "Bag", "rows": [[t, *box] for t in range(int(start), int(end) + 1)]}]
    for change, follow in (("placement", "follow_after"), ("removal", "follow")):
        part = stay.get(change) or {}
        steps = (part.get(follow) or {}).get("steps") or []
        if steps:
            out.append({"label": (part.get("person") or {}).get("label") or "Person",
                        "rows": [[round(s["t"], 1), *short(s["box"], size)] for s in steps if s["box"]]})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "demo")
    parser.add_argument("--cache-dir", type=Path, help="where the video memories are kept")
    parser.add_argument("--skip-video", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from src.object_history.pipeline import HistoryRequest, run_history
    from src.video_memory import ask as asking
    from src.video_memory.build import DEFAULT_CACHE, Models, build_memory

    models = Models()
    memory = asking.open_memory(build_memory(VIDEO, args.cache_dir or DEFAULT_CACHE, models=models,
                                             progress=lambda *a: None))
    size, last, items = tuple(memory.data["size"]), None, {}
    # Objects first: following them needs the graphics memory that Qwen takes later.
    for number in sorted(range(len(QUESTIONS)), key=lambda n: QUESTIONS[n]["kind"] != "object"):
        asked, started = QUESTIONS[number], time.perf_counter()
        if asked["kind"] == "object":
            result = run_history(HistoryRequest(video=VIDEO, object_phrase="bag", question=asked["q"]),
                                 segmenter=lambda: models.get("segmenter"))
            facts = [[round(e["start"], 1), e["text"]] for e in result["events"]]
            boxes = object_boxes(result, size)
            # the last sentence lists every other bag in the room
            answer = result["answer"].split(" Other resting bag candidates")[0]
        else:
            result = asking.ask(memory, asked["q"], models, run_root=args.out / "runs",
                                last_person=None if asked.get("new") else last)
            last = result["person"]["id"]
            answer, facts, boxes = result["answer"], [], person_boxes(memory, result, size)
            for fact in result["facts"]:
                clock, _, said = fact.partition(": ")
                if clock[:1].isdigit():
                    minutes, seconds = clock.split("-")[0].split(":")
                    facts.append([60 * int(minutes) + int(seconds), said])
        items[number] = {"group": asked["group"], "q": asked["q"], "answer": answer, "facts": facts,
                         "seek": asked["seek"], "note": asked.get("note", ""), "boxes": boxes,
                         "seconds": round(time.perf_counter() - started)}
        print(f"{asked['q']}\n  {answer}\n  {items[number]['seconds']} s", flush=True)
    (args.out / "answers.json").write_text(json.dumps([items[n] for n in sorted(items)], ensure_ascii=False,
                                                      separators=(",", ":")), encoding="utf-8")
    if not args.skip_video:
        run = ["ffmpeg", "-v", "error", "-y"]
        subprocess.run([*run, "-i", str(VIDEO), "-an", "-vf", "hqdn3d=4:3:9:9,fps=6,scale=768:432", "-c:v", "libx264",
                        "-preset", "slower", "-crf", "33", "-g", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        str(args.out / "bus.mp4")], check=True)
        subprocess.run([*run, "-ss", "762", "-i", str(VIDEO), "-frames:v", "1", "-vf", "scale=1024:-2",
                        str(args.out / "poster.jpg")], check=True)


if __name__ == "__main__":
    main()
