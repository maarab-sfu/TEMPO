"""Ask every method the questions of scripts/make_questions.py and compare the answers.

    python scripts/eval_questions.py run --split dev --methods blind uniform clip notes lookup
    python scripts/eval_questions.py score --split test

Methods that look at the video (the marked image plus ``FRAMES`` frames, Qwen2.5-VL-3B unless it says 7b):
    blind      the question alone, no image: how much can be guessed
    uniform    frames spread evenly over the video
    clip       frames most similar to the marked person (CLIP)
    near       MEVA: frames from 15 s before to 15 s after the asked time
    uniform7b  as uniform, with Qwen2.5-VL-7B in 4 bits
Methods that use who-is-who, from the tracks of scripts/eval_chirla.py or the memory of a MEVA video:
    notes      the same 3B model reads when the marked person was in view, or looks at them at the asked time
    lookup     a program reads the answer from the same notes (CHIRLA only)
    notes:X, lookup:X   the same with the tracks of method X, for example lookup:botsort_yolo11n
Methods for short actions (questions ``now`` and ``what``):
    closeup    the 3B model looks at a close-up of the marked person at the asked moment
    actions    the recogniser of src/video_memory/actions.py looks at the same close-ups
Every method picks one option by the probability of its letter, so no answer has to be interpreted.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import io
import json
from math import comb
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from eval_chirla import AWAY, FPS, OUT as CHIRLA_OUT, overlaps, read_tracks  # noqa: E402
from make_questions import stays, visit_range, VISITS  # noqa: E402

BENCH = ROOT / "data" / "benchmarks"
OUT = ROOT / "outputs" / "questions"
FRAMES = 32
NEVER = "They do not come back"
SYSTEM = "You answer multiple-choice questions about a video. Answer with the letter of the best option only."


def clock(t):
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def seconds_of(option):
    minute, second = option.split(":")
    return 60 * int(minute) + int(second)


# -- pictures ----------------------------------------------------------------------------

def read_frame(path, t, frame=None):
    """One frame of the original video; ``frame`` counts from 1 (CHIRLA's labels)."""
    reader = cv2.VideoCapture(str(ROOT / path))
    reader.set(cv2.CAP_PROP_POS_FRAMES, frame - 1 if frame else round(t * reader.get(cv2.CAP_PROP_FPS)))
    ok, image = reader.read()
    reader.release()
    if not ok:
        raise RuntimeError(f"{path}: no frame at {t}")
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def as_file(image):
    stream = io.BytesIO()
    image.save(stream, "PNG")
    return stream


def draw_people(image, people, color=(255, 0, 0)):
    image = image.copy()
    draw, font = ImageDraw.Draw(image), ImageFont.load_default(28)
    for person in people:
        box = person["box"]
        draw.rectangle(box, outline=color, width=4)
        if person["label"]:
            place = (box[0], max(0, box[1] - 34))
            draw.rectangle((*place, place[0] + 26, place[1] + 34), fill=color)
            draw.text((place[0] + 5, place[1]), person["label"], fill="white", font=font)
    return image


def marked(question):
    """[(text, image)] for every marked moment."""
    return [(f"The marked image, at {clock(m['t'])}:",
             draw_people(read_frame(question["path"], m["t"], m["frame"]), m["people"])) for m in question["marks"]]


class Video:
    """The stored frames of one video, one per second: the same pictures for every method."""

    def __init__(self, question):
        from src.object_history import video as videos
        from src.object_history.scan import run_scan
        from src.video_memory import build

        config = build.MemoryConfig().scan_config()
        path = ROOT / question["path"]
        folder = (CHIRLA_OUT / "memory" / question["video"] if question["dataset"] == "chirla"
                  else build.memory_folder(path, OUT / "memory"))
        scan = run_scan(videos.probe(path).path, folder / f"scan-{build._hash(config.key())}", config,
                        build._default_segmenter, lambda *a: None)
        self.times = np.array([s.t for s in scan.samples])
        self.paths = [scan.image_path(s) for s in scan.samples]
        self.folder, self._clip = folder, None

    def frames(self, picks):
        return [(f"{clock(self.times[i])}:", Image.open(self.paths[i]).convert("RGB")) for i in sorted(set(picks))]

    def uniform(self, low=0.0, high=1e9):
        inside = np.flatnonzero((self.times >= low) & (self.times <= high))
        return inside[np.linspace(0, len(inside) - 1, min(FRAMES, len(inside))).round().astype(int)].tolist()

    def similar(self, crops, clip):
        """The frames most like the marked people, at least 2 s apart."""
        if self._clip is None:
            stored = self.folder / "eval_frames_clip.npy"
            if not stored.is_file():
                np.save(stored, clip.encode_images(self.paths, batch_size=64))
            self._clip = np.load(stored)
        score, picks = (self._clip @ clip.encode_images([as_file(c) for c in crops]).T).max(axis=1), []
        for i in np.argsort(-score):
            if all(abs(self.times[i] - self.times[j]) >= 2 for j in picks):
                picks.append(int(i))
            if len(picks) == FRAMES:
                break
        return picks


# -- asking the model ----------------------------------------------------------------------

def letters(question):
    return "\n".join(f"{chr(65 + k)}. {o}" for k, o in enumerate(question["options"]))


def choose(vlm, question, parts):
    """Probabilities of the options. ``parts`` holds texts and (text, image) pairs shown before the question."""
    import torch

    content, images = [], []
    for part in parts:
        if isinstance(part, str):
            content.append({"type": "text", "text": part})
        else:
            content += [{"type": "text", "text": part[0]}, {"type": "image"}]
            images.append(part[1])
    content.append({"type": "text", "text": f"Question: {question['question']}\nOptions:\n{letters(question)}\n"
                                            "Answer with the option's letter only."})
    prompt = vlm.processor.apply_chat_template([{"role": "system", "content": SYSTEM},
                                                {"role": "user", "content": content}], tokenize=False,
                                               add_generation_prompt=True)
    inputs = vlm.processor(text=[prompt], images=images or None, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        logits = vlm.model(**inputs, logits_to_keep=1).logits[0, -1].float()
    ids = [vlm.processor.tokenizer.encode(chr(65 + k), add_special_tokens=False)[0]
           for k in range(len(question["options"]))]
    return logits[ids].softmax(0).cpu().tolist()


# -- who is who ----------------------------------------------------------------------------

class Tracks:
    """The identities one method found in one CHIRLA video."""

    def __init__(self, method, video):
        self.frames = read_tracks(CHIRLA_OUT / "tracks" / method / f"{video}.txt")
        seen = defaultdict(list)
        for frame, (ids, _) in self.frames.items():
            for i in set(ids.tolist()):
                seen[i].append(frame)
        self.visits = {i: [((a - 1) / FPS, (b - 1) / FPS) for a, b in stays(f)] for i, f in seen.items()}

    def who(self, mark):
        """The identity under the marked box, looking up to one second around it."""
        box = np.array([mark["people"][0]["box"]], float)
        for step in range(0, FPS + 1):
            for frame in {mark["frame"] - step, mark["frame"] + step}:
                if frame in self.frames:
                    ids, boxes = self.frames[frame]
                    table = overlaps(box, boxes)[0]
                    if table.max() >= 0.3:
                        return int(ids[table.argmax()])
        return None


def chirla_notes(question, tracks):
    """What the memory says, as text."""
    lines = [f"Notes from watching the whole video, which lasts {clock(question['duration'])}:"]
    found = [tracks.who(m) for m in question["marks"]]
    for mark, who in zip(question["marks"], found):
        lines.append(f"The person marked at {clock(mark['t'])} " + (f"is person {who}." if who is not None
                                                                   else "was not recognised."))
    for who in dict.fromkeys(w for w in found if w is not None):
        spans = tracks.visits[who]
        lines.append(f"Person {who} was in view {len(spans)} separate time{'s' * (len(spans) != 1)}: "
                     + ", ".join(f"{clock(a)} to {clock(b)}" for a, b in spans) + ".")
    return "\n".join(lines)


def chirla_lookup(question, tracks):
    """The option a program reads from the tracks, or None if the marked person was not tracked."""
    found, options = [tracks.who(m) for m in question["marks"]], question["options"]
    if None in found:
        return None
    if question["kind"] == "same":
        return options.index("Yes" if found[0] == found[1] else "No")
    spans, t = tracks.visits[found[0]], question["marks"][0]["t"]
    if question["kind"] == "visits":
        return options.index(VISITS[visit_range(len(spans))][0])
    current = min(range(len(spans)), key=lambda k: max(spans[k][0] - t, t - spans[k][1], 0))
    if question["kind"] == "leave":
        value = spans[current][1]
    elif current + 1 == len(spans):
        return options.index(NEVER)
    else:
        value = spans[current + 1][0]
    return min((k for k, o in enumerate(options) if o != NEVER), key=lambda k: abs(seconds_of(options[k]) - value))


def person_at(memory, t, box):
    """Index of the remembered person under a box, or None."""
    best, found = 0.3, None
    for index, person in enumerate(memory.people):
        if person["first_seen"] - 1 <= t <= person["last_seen"] + 1:
            row = min(person["track"], key=lambda r: abs(r[0] - t))
            if abs(row[0] - t) <= 1:
                value = overlaps(np.array([box], float), np.array([row[1:5]], float))[0, 0]
                if value > best:
                    best, found = value, index
    return found


def meva_parts(question, memory, models):
    """The marked people found again at the asked time: the same pictures for the model, with the marks moved along."""
    from src.video_memory import ask as asking

    mark, (start, end) = question["marks"][0], question["window"]
    low, high = max(0.0, (start + end) / 2 - 15), (start + end) / 2 + 15
    found = [person_at(memory, mark["t"], p["box"]) for p in mark["people"]]
    identities = [None if i is None else memory.people[i]["identity"] for i in found]
    parts, scan = [], memory.scan()
    if question["kind"] == "now":  # asked about this moment: say so, the window below is wider
        parts.append(f"The question is about {clock(mark['t'])}.")
    if len(found) == 1 and found[0] is not None:
        span = f"between {asking.text.clock(low)} and {asking.text.clock(high)}"
        story = asking.ask_about_person(memory, f"What does this person do {span}?", memory.people[found[0]]["id"],
                                        models, OUT / "runs")
        parts.append(f"Notes about the marked person {span}:\n{story['answer']}")
    samples = [s for s in scan.samples if low <= s.t <= high]
    for sample in [samples[round(k)] for k in np.linspace(0, len(samples) - 1, min(8, len(samples)))]:
        here = []
        for person, identity in zip(mark["people"], identities):
            for track in (p for p in memory.people if identity is not None and p["identity"] == identity):
                row = min(track["track"], key=lambda r: abs(r[0] - sample.t))
                if abs(row[0] - sample.t) <= 0.6:
                    here.append({"label": person["label"], "box": row[1:5]})
                    break
        if here:
            parts.append((f"{clock(sample.t)}, the same marks:", draw_people(read_frame(question["path"], sample.t), here)))
    return parts or ["The marked people were not found again at that time."]


def asked_moment(question):
    """The second the question names; "at about 1:48" is the middle of that second."""
    if question["kind"] == "now":
        return question["marks"][0]["t"]
    return int(sum(question["window"]) / 2) + 0.5


def marked_rows(question, memory):
    """Where the system saw the marked person around the asked moment: [time, x1, y1, x2, y2] in video pixels."""
    mark, t = question["marks"][0], asked_moment(question)
    box, rows = mark["people"][0]["box"], []
    index = person_at(memory, mark["t"], box)
    if index is not None:
        identity = memory.people[index]["identity"]
        rows = sorted(r[:5] for p in memory.people if p["identity"] == identity for r in p["track"] if abs(r[0] - t) <= 3)
    return rows or ([[t, *box]] if question["kind"] == "now" else [])


def closeup_parts(question, memory):
    from src.object_history import video as videos
    from src.video_memory import actions

    rows = marked_rows(question, memory)
    if not rows:
        return ["The marked person was not found again at that time."]
    pictures = actions.closeups(videos.probe(ROOT / question["path"]), [(asked_moment(question), rows)])[0]
    return [("Close-up of the marked person (in the middle) at the asked time, 4 pictures per second:" if k == 0 else "",
             Image.fromarray(p.transpose(1, 2, 0))) for k, p in enumerate(pictures[::2])]


def recognise(question, memory, network):
    """Probabilities of the options, from three overlapping close-ups."""
    from src.object_history import video as videos
    from src.video_memory import actions

    rows, t = marked_rows(question, memory), asked_moment(question)
    if not rows:
        return [1 / len(question["options"])] * len(question["options"])
    found = network(videos.probe(ROOT / question["path"]), [(t + d, rows) for d in (-0.5, 0.0, 0.5)]).mean(axis=0)
    return [float(found[actions.ACTIONS.index(o)]) for o in question["options"]]


# -- running -------------------------------------------------------------------------------

def load_7b():
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    class Large:
        name = "Qwen/Qwen2.5-VL-7B-Instruct"
        processor = AutoProcessor.from_pretrained(name, min_pixels=256 * 28 * 28, max_pixels=512 * 28 * 28)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            name, device_map="cuda", attn_implementation="sdpa", quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)).eval()

    return Large


def run(questions, methods, target):
    from src.video_memory import ask as asking
    from src.video_memory.build import Models, build_memory

    models, large, video, name, memory, tracks, network = Models(), None, None, None, None, {}, None
    done = {}
    if target.is_file():
        done = {(r["id"], r["method"]): r for r in map(json.loads, target.read_text(encoding="utf-8").splitlines())}
    target.parent.mkdir(parents=True, exist_ok=True)
    for number, question in enumerate(questions, start=1):
        if question["video"] != name:
            video, memory, tracks, name = None, None, {}, question["video"]
        for method in methods:
            base, _, source = method.partition(":")
            chirla = question["dataset"] == "chirla"
            if (question["id"], method) in done or (base == "near" and chirla) \
                    or ((base == "lookup" or (source and base != "actions")) and not chirla) \
                    or (base in ("closeup", "actions") and chirla):
                continue
            started, probabilities, notes = time.perf_counter(), None, None
            if base in ("notes", "lookup") and chirla:
                source = source or "full"
                tracks.setdefault(source, Tracks(source, name))
            if base == "lookup":
                answer = chirla_lookup(question, tracks[source])
            else:
                if base == "blind":
                    parts = []
                elif base == "notes" and chirla:
                    notes = chirla_notes(question, tracks[source])
                    parts = [notes]
                elif base in ("notes", "closeup", "actions"):
                    if memory is None:
                        memory = asking.open_memory(build_memory(ROOT / question["path"], OUT / "memory", models=models,
                                                                 progress=lambda *a: None))
                        started = time.perf_counter()
                    if base == "actions":
                        from src.video_memory.actions import ActionRecogniser, WEIGHTS

                        network = network or ActionRecogniser(Path(source) if source else WEIGHTS)
                        parts, probabilities = [], recognise(question, memory, network)
                    else:
                        found = meva_parts(question, memory, models) if base == "notes" else closeup_parts(question, memory)
                        parts = marked(question) + found
                    notes = "\n".join(p if isinstance(p, str) else f"[image] {p[0]}" for p in parts)
                else:
                    video = video or Video(question)
                    if base == "near":
                        middle = sum(question["window"]) / 2
                        picks = video.uniform(middle - 15, middle + 15)
                    elif base == "clip":
                        crops = [read_frame(question["path"], m["t"], m["frame"]).crop(tuple(p["box"]))
                                 for m in question["marks"] for p in m["people"]]
                        picks = video.similar(crops, models.get("clip"))
                    else:
                        picks = video.uniform()
                    parts = [*marked(question), "Frames of the video, in order, each with its time:", *video.frames(picks)]
                if base.endswith("7b"):
                    large = large or load_7b()
                probabilities = probabilities or choose(large if base.endswith("7b") else models.get("vlm"), question, parts)
                answer = int(np.argmax(probabilities))
            row = {"id": question["id"], "method": method, "dataset": question["dataset"], "kind": question["kind"],
                   "group": question["group"], "truth": question["answer"], "answer": answer,
                   "probabilities": probabilities, "seconds": round(time.perf_counter() - started, 2), "notes": notes}
            with target.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
        if number % 10 == 0 or number == len(questions):
            print(f"{number}/{len(questions)} questions", flush=True)


# -- scoring -------------------------------------------------------------------------------

def mcnemar(a, b):
    """Two-sided exact test on the questions only one of two methods got right."""
    first, second = int(np.sum(a & ~b)), int(np.sum(~a & b))
    n = first + second
    tail = sum(comb(n, k) for k in range(min(first, second) + 1)) / 2 ** n if n else 1.0
    return first, second, min(1.0, 2 * tail)


def interval(values, groups, draws=5000):
    """Mean and 95% bootstrap interval, drawing whole groups (sequences or cameras)."""
    names = sorted(set(groups))
    sums = np.array([[values[groups == g].sum(), (groups == g).sum()] for g in names], float)
    picks = np.random.default_rng(0).integers(0, len(names), (draws, len(names)))
    total = sums[picks].sum(axis=1)
    return 100 * values.mean(), *(100 * np.percentile(total[:, 0] / total[:, 1], [2.5, 97.5]))


def score(questions, target, main_method="notes"):
    rows = defaultdict(dict)
    for line in target.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        rows[row["method"]][row["id"]] = row
    out = {}
    for dataset in ("chirla", "meva"):
        mine = [q for q in questions if q["dataset"] == dataset]
        groups = np.array([q["group"] for q in mine])
        kinds = list(dict.fromkeys(q["kind"] for q in mine))
        right = {m: np.array([r[q["id"]]["answer"] == q["answer"] for q in mine]) for m, r in rows.items()
                 if mine and all(q["id"] in r for q in mine)}
        print(f"\n{dataset}: {len(mine)} questions, {len(set(groups))} groups, chance "
              f"{100 * np.mean([1 / len(q['options']) for q in mine] or [0]):.0f}%")
        for method, correct in right.items():
            mean, low, high = interval(correct.astype(float), groups)
            row = {"accuracy": mean, "low": low, "high": high, "n": len(mine), "seconds": float(np.median(
                [rows[method][q["id"]]["seconds"] for q in mine])),
                   "kinds": {k: 100 * float(correct[[q["kind"] == k for q in mine]].mean()) for k in kinds}}
            if main_method in right and method != main_method:
                difference = interval(right[main_method].astype(float) - correct, groups)
                first, second, p = mcnemar(right[main_method], correct)
                row["main_minus_this"] = {"points": difference[0], "low": difference[1], "high": difference[2],
                                          "only_main_right": first, "only_this_right": second, "p": p}
            out.setdefault(dataset, {})[method] = row
            print(f"  {method:24}{mean:5.1f}  [{low:.1f}, {high:.1f}]  "
                  + "  ".join(f"{k} {v:.0f}" for k, v in row["kinds"].items())
                  + (f"   p={row['main_minus_this']['p']:.2g}" if "main_minus_this" in row else ""))
    return out


def by_action(correct, actions):
    """Accuracy averaged over the actions, so that frequent ones do not dominate."""
    return 100 * float(np.mean([correct[actions == a].mean() for a in np.unique(actions)]))


def action_interval(values, actions, cameras, draws=5000):
    """`by_action` of the values, with a 95% interval from drawing whole cameras."""
    generator, names = np.random.default_rng(0), np.unique(cameras)
    places = {c: np.flatnonzero(cameras == c) for c in names}
    drawn = []
    for _ in range(draws):
        rows = np.concatenate([places[c] for c in generator.choice(names, len(names))])
        drawn.append(by_action(values[rows], actions[rows]))
    return [by_action(values, actions), *(float(v) for v in np.percentile(drawn, [2.5, 97.5]))]


def score_actions(questions, target, new="actions", old="notes", same_room="bus.G506"):
    """Test 3 of docs/evaluation_protocol.md: every kind of question, with and without the camera in the known room."""
    rows = defaultdict(dict)
    for line in target.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        rows[row["method"]][row["id"]] = row
    out = {}
    for kind in ("now", "what"):
        for name, left_out in (("all cameras", None), (f"without {same_room}", same_room)):
            mine = [q for q in questions if q["kind"] == kind and q["group"] != left_out]
            cameras = np.array([q["group"] for q in mine])
            actions = np.array([q["options"][q["answer"]] for q in mine])
            right = {m: np.array([float(r[q["id"]]["answer"] == q["answer"]) for q in mine])
                     for m, r in rows.items() if mine and all(q["id"] in r for q in mine)}
            part = out[f"{kind}, {name}"] = {"n": len(mine), "cameras": len(set(cameras)), "methods": {}}
            print(f"\n{kind}, {name}: {len(mine)} questions, {len(set(cameras))} cameras")
            for method, correct in right.items():
                mean, low, high = action_interval(correct, actions, cameras)
                row = part["methods"][method] = {
                    "by_action": mean, "low": low, "high": high, "plain": 100 * float(correct.mean()),
                    "actions": {str(a): [100 * float(correct[actions == a].mean()), int((actions == a).sum())]
                                for a in np.unique(actions)},
                    "cameras": {str(c): 100 * float(correct[cameras == c].mean()) for c in np.unique(cameras)}}
                print(f"  {method:12}{mean:5.1f}  [{low:.1f}, {high:.1f}]  plain {row['plain']:.1f}  "
                      + "  ".join(f"{a} {v[0]:.0f}" for a, v in row["actions"].items()))
            if new in right and old in right:
                gain = part["gain"] = action_interval(right[new] - right[old], actions, cameras)
                print(f"  {new} minus {old}: {gain[0]:+.1f}  [{gain[1]:+.1f}, {gain[2]:+.1f}]")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("run", "score"))
    parser.add_argument("--split", choices=("dev", "test", "actions", "actions_small", "actions_dev"), required=True)
    parser.add_argument("--methods", nargs="+", default=["blind", "uniform", "clip", "near", "notes", "lookup"])
    parser.add_argument("--dataset", choices=("chirla", "meva"))
    args = parser.parse_args()
    questions = json.loads((BENCH / f"people_questions_{args.split}.json").read_text(encoding="utf-8"))
    questions = [q for q in questions if args.dataset in (None, q["dataset"])]
    target = OUT / f"answers_{args.split}.jsonl"
    if args.action == "run":
        run(questions, args.methods, target)
    else:
        results = (score_actions if args.split.startswith("actions") else score)(questions, target)
        (OUT / f"scores_{args.split}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
