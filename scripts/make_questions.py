"""Questions about marked people, with answers computed from public labels. No model is involved.

    python scripts/make_questions.py                  # test questions -> data/benchmarks/people_questions_test.json
    python scripts/make_questions.py --split actions  # short actions (test 3); actions_dev for checking
    python scripts/make_questions.py --split dev      # for checking the scripts: CHIRLA's training sequences, MEVA bus.G331

CHIRLA (people keep their number through the whole video), one person marked by a box at one moment:
    leave   when do they next go out of view?          4 times
    return  when do they come back?                    3 times, or "they do not come back"
    visits  how many separate times are they in view?  4 ranges
    same    are the people marked in two images one?   yes or no
MEVA (every activity has its own person number; numbers whose boxes coincide are joined into one person):
    who     which of the people marked at another moment puts an object down or picks it up?   2 to 4 people
    now     what does the marked person do at this moment (test 3 only)?                      4 actions
    what    what does the person marked at another moment do at this time?                     4 actions
Rules: docs/evaluation_protocol.md.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_chirla import AWAY, DATA as CHIRLA, FPS, names, overlaps, read_truth  # noqa: E402

BENCH = ROOT / "data" / "benchmarks"
MEVA = {"test": [(ROOT / "data/datasets/meva_test", c) for c in
                 ("school.G638", "school.G330", "hospital.G436", "school.G336", "bus.G508")],
        "dev": [(ROOT / "data/datasets/meva_demo", "bus.G331")],
        "actions": [(ROOT / "data/datasets/meva_action_test", c) for c in
                    ("bus.G506", "hospital.G341", "school.G424", "school.G328", "bus.G505", "school.G339")],
        "actions_dev": [(ROOT / "data/datasets/meva_demo", "bus.G331")]}
SMALL = (60, 80)   # ... and of the people in the split actions_small
PER_ACTION = 12    # test 3: questions about one action per video
PER_VIDEO = 2      # CHIRLA questions of each kind per video
MIN_HEIGHT = 80    # pixels, so that the marked person can be recognised
APART = 10.0       # seconds between two time options
EARLIER = 10.0     # MEVA: the mark is at least this far from the asked moment
ACTIONS = {
    "person_sits_down": "sits down", "person_stands_up": "stands up", "person_texts_on_phone": "uses a phone in the hand",
    "person_talks_on_phone": "talks on a phone", "person_talks_to_person": "talks to another person",
    "person_reads_document": "reads a document", "person_puts_down_object": "puts down an object",
    "person_picks_up_object": "picks up an object", "person_enters_scene_through_structure": "comes in through a door",
    "person_exits_scene_through_structure": "goes out through a door",
}
HANDOVER = {"person_puts_down_object": "puts an object down", "person_picks_up_object": "picks an object up"}


VISITS = (("once", 1), ("2 or 3 times", 3), ("4 to 6 times", 6), ("7 times or more", 10 ** 6))


def visit_range(count):
    return next(k for k, (_, most) in enumerate(VISITS) if count <= most)


def clock(t):
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def shuffled(rng, right, wrong):
    """(options, index of the right one), in random order."""
    options = [right, *wrong]
    rng.shuffle(options)
    return options, options.index(right)


def other_times(rng, truth, pool, low, high, count, before=0):
    """Wrong times, ``before`` of them earlier than the truth, so that "the earliest one" is no better than a guess.

    Moments when somebody really left or came are used first, then random ones. None if there is no room.
    """
    chosen = []
    parts = [(low, truth, before), (truth, high, count - before)] if truth is not None else [(low, high, count)]
    for start, end, wanted in parts:
        real = [t for t in pool if start <= t <= end]
        rng.shuffle(real)
        found = 0
        for t in real + [rng.uniform(start, end) for _ in range(200)]:
            if found < wanted and all(abs(t - c) >= APART for c in [truth, *chosen] if c is not None):
                chosen.append(t)
                found += 1
        if found < wanted:
            return None
    return chosen


# -- CHIRLA ------------------------------------------------------------------------------

def stays(frames):
    """Frame numbers -> [(first, last)], split where the person is away for more than ``AWAY`` seconds."""
    frames = sorted(frames)
    out, start = [], frames[0]
    for a, b in zip(frames, frames[1:]):
        if b - a > AWAY * FPS:
            out.append((start, a))
            start = b
    return out + [(start, frames[-1])]


def clear_frames(truth):
    """{person: [frames where they are large, not covered by somebody else and not cut at the top]}"""
    out = defaultdict(list)
    for frame, (ids, boxes) in truth.items():
        table = overlaps(boxes, boxes)
        for k, person in enumerate(ids.tolist()):
            others = [table[k, j] for j in range(len(ids)) if j != k]
            if boxes[k, 3] - boxes[k, 1] >= MIN_HEIGHT and boxes[k, 1] > 5 and max(others, default=0) < 0.2:
                out[person].append(frame)
    return out


def chirla_questions(split, rng):
    out, leave_places, return_places, visit_ranges = [], [0] * 4, [0] * 4, [0] * 4
    for sequence, name in names(split):
        counted = set()
        truth, length = read_truth(sequence, name)
        seen = defaultdict(list)
        for frame, (ids, _) in truth.items():
            for i in ids.tolist():
                seen[i].append(frame)
        visits, clear, duration = {i: stays(f) for i, f in seen.items()}, clear_frames(truth), length / FPS
        seconds = lambda frame: (frame - 1) / FPS  # noqa: E731
        ends = [seconds(v[1]) for spans in visits.values() for v in spans if length - v[1] > AWAY * FPS]
        starts = [seconds(v[0]) for spans in visits.values() for v in spans[1:]]

        def mark(person, span, margin=0):
            usable = [f for f in clear[person] if span[0] <= f <= span[1] - margin * FPS]
            if not usable:
                return None
            frame = rng.choice(usable)
            ids, boxes = truth[frame]
            return {"frame": frame, "t": round(seconds(frame), 2),
                    "people": [{"label": "", "box": boxes[ids.tolist().index(person)].round(1).tolist()}]}

        def add(kind, text, options, answer, marks, person):
            number = sum(q["kind"] == kind and q["video"] == f"{sequence}_{name}" for q in out)
            out.append({"id": f"{sequence}_{name.split('_2023')[0]}_{kind}_{number}", "dataset": "chirla", "kind": kind,
                        "video": f"{sequence}_{name}", "group": sequence, "duration": round(duration, 1),
                        "path": f"data/datasets/chirla/videos/{sequence}/{name}.avi",
                        "question": text, "options": options, "answer": answer, "marks": marks, "person": person})

        people = sorted(visits)
        slots = [(p, k) for p in people for k in range(len(visits[p]))]
        away = "out of view for more than 5 seconds"

        def leave_question():
            """One question with the right time at the place among the four that is used least so far."""
            for place in sorted(range(4), key=lambda n: (leave_places[n], rng.random())):
                rng.shuffle(slots)
                for person, k in slots:
                    span = visits[person][k]
                    if length - span[1] <= AWAY * FPS or (person, k) in asked:
                        continue
                    shown, right = mark(person, span, margin=APART), seconds(span[1])
                    wrong = shown and other_times(rng, right, ends, shown["t"] + APART, duration - AWAY, 3, place)
                    if wrong:
                        return place, person, k, shown, right, wrong
            return None

        asked = set()
        for _ in range(PER_VIDEO):
            found = leave_question()
            if found:
                place, person, k, shown, right, wrong = found
                leave_places[place] += 1
                asked.add((person, k))
                options, answer = shuffled(rng, clock(right), [clock(t) for t in wrong])
                add("leave", f"The marked person is in view at {clock(shown['t'])}. When after that do they first go "
                             f"{away}?", options, answer, [shown], person)

        for _ in range(PER_VIDEO):
            rng.shuffle(slots)
            comes_back = return_places[3] > min(return_places[:3])  # as many "never" as each of the other places
            for person, k in slots:
                span, later = visits[person][k], k + 1 < len(visits[person])
                if later != comes_back or (person, k, "back") in asked or length - span[1] <= 2 * AWAY * FPS:
                    continue
                shown = mark(person, span)
                right = seconds(visits[person][k + 1][0]) if later else None
                place = return_places.index(min(return_places[:3]))
                wrong = shown and (other_times(rng, right, starts, seconds(span[1]), duration, 2, place) if later
                                   else other_times(rng, None, starts, seconds(span[1]), duration, 3))
                if wrong:
                    return_places[place if later else 3] += 1
                    asked.add((person, k, "back"))
                    never = "They do not come back"
                    options, answer = shuffled(rng, clock(right) if later else never,
                                               [clock(t) for t in wrong] + ([never] if later else []))
                    add("return", f"The marked person is in view at {clock(shown['t'])} and later goes {away}. When do "
                                  f"they first come back into view after that?", options, answer, [shown], person)
                    break

        for _ in range(PER_VIDEO):
            rng.shuffle(people)
            for person in sorted(people, key=lambda p: visit_ranges[visit_range(len(visits[p]))]):
                shown = person not in counted and mark(person, (1, length))
                if shown:
                    right = visit_range(len(visits[person]))
                    options, answer = shuffled(rng, VISITS[right][0], [v[0] for v in VISITS if v != VISITS[right]])
                    add("visits", "How many separate times is the marked person in view during the whole video? Count a "
                                  "new time only when they were away for more than 5 seconds.", options, answer, [shown],
                        person)
                    visit_ranges[right] += 1
                    counted.add(person)
                    break

        for same in (True, False):
            rng.shuffle(slots)
            pairs = ((a, b) for a in slots for b in slots
                     if (a[0] == b[0]) == same and visits[a[0]][a[1]][1] + AWAY * FPS < visits[b[0]][b[1]][0])
            for a, b in pairs:
                first, second = mark(a[0], visits[a[0]][a[1]]), mark(b[0], visits[b[0]][b[1]])
                if first and second:
                    add("same", f"One person is marked at {clock(first['t'])} and one at {clock(second['t'])}. Is it the "
                                f"same person?", ["Yes", "No"], 0 if same else 1, [first, second], a[0])
                    break
    return out


# -- MEVA --------------------------------------------------------------------------------

def activities(folder, truth):
    """[(activity, start, end, "clip:actor")] in seconds of the joined video."""
    from fetch_meva_demo import ACT_NAME, ACTOR

    out = []
    for index, clip in enumerate(truth["clips"]):
        for path in (folder / "meva-data-repo").glob(f"annotation/DIVA-phase-2/MEVA/**/{clip['name']}.activities.yml"):
            for line in path.open(encoding="utf-8"):
                name = ACT_NAME.search(line)
                if not name or name[1] not in ACTIONS:
                    continue
                for actor, start, end in ACTOR.findall(line):
                    out.append((name[1], (clip["offset_frames"] + int(start)) / truth["fps"],
                                (clip["offset_frames"] + int(end)) / truth["fps"], f"{index}:{actor}"))
    return out


def joined(samples):
    """{label number: person}: two numbers are one person if their boxes coincide whenever both are there."""
    together, close, parent = Counter(), Counter(), {}

    def root(i):
        while parent.setdefault(i, i) != i:
            i = parent[i]
        return i

    for rows in samples.values():
        table = overlaps(_array([r[1:5] for r in rows]), _array([r[1:5] for r in rows]))
        for i, first in enumerate(rows):
            root(first[0])
            for j in range(i + 1, len(rows)):
                pair = tuple(sorted((first[0], rows[j][0])))
                together[pair] += 1
                close[pair] += table[i, j] >= 0.7
    for (a, b), count in together.items():
        if close[a, b] >= 0.8 * count:
            parent[root(a)] = root(b)
    return {i: root(i) for i in list(parent)}


def spread(acts, rng, most):
    """At most ``most`` labels of each action, drawn at random."""
    kinds = defaultdict(list)
    for act in acts:
        kinds[act[0]].append(act)
    return sorted((a for rows in kinds.values() for a in rng.sample(rows, min(most, len(rows)))), key=lambda a: a[1])


MEVA["actions_small"] = MEVA["actions"]


def meva_questions(split, rng):
    out, short = [], split.startswith("actions")
    for folder, camera in MEVA[split]:
        truth = json.loads((folder / f"gt_{camera}.json").read_text(encoding="utf-8"))
        samples = json.loads((folder / f"gt_people_{camera}.json").read_text(encoding="utf-8"))["samples"]
        boxes = defaultdict(dict)  # person -> {second: box}
        for t, rows in samples.items():
            for row in rows:
                boxes[row[0]][float(t)] = row[1:5]
        same = joined(samples)
        merged = defaultdict(dict)
        for number, rows in boxes.items():
            merged[same[number]].update(rows)
        boxes = merged
        acts = [(*a[:3], same[a[3]]) for a in activities(folder, truth) if a[3] in same]
        duration = sum(c["frames"] for c in truth["clips"]) / truth["fps"]

        def add(kind, text, options, answer, t, people, person, window):
            number = sum(q["kind"] == kind and q["video"] == camera for q in out)
            out.append({"id": f"{camera}_{kind}_{number}", "dataset": "meva", "kind": kind, "video": camera,
                        "group": camera, "duration": round(duration, 1), "path":
                        (folder / f"meva_{camera}.30min.mp4").relative_to(ROOT).as_posix(), "question": text,
                        "options": options, "answer": answer, "person": person, "window": [round(w, 2) for w in window],
                        "marks": [{"frame": None, "t": t, "people": people}]})

        def big(box):
            height = box[3] - box[1]
            return SMALL[0] <= height < SMALL[1] if split == "actions_small" else height >= MIN_HEIGHT

        def alone(person, t):
            mine = boxes[person][t]
            others = [b[t] for p, b in boxes.items() if p != person and t in b]
            return not others or overlaps(_array([mine]), _array(others)).max() < 0.5

        def wrong_actions(person, start, end):
            near = {a[0] for a in acts if a[3] == person and a[1] <= end + 15 and a[2] >= start - 15}
            return rng.sample([v for k, v in ACTIONS.items() if k not in near], 3)

        if short:
            def moment(act):
                """The labelled second nearest to the middle of the action, if the person can be marked then."""
                middle = (act[1] + act[2]) / 2
                t = min(boxes[act[3]], key=lambda t: abs(t - middle))
                return t if abs(t - middle) <= 0.5 and big(boxes[act[3]][t]) and alone(act[3], t) else None

            for act in spread([a for a in acts if moment(a) is not None], rng, PER_ACTION):
                name, start, end, person = act
                t = moment(act)
                options, answer = shuffled(rng, ACTIONS[name], wrong_actions(person, start, end))
                add("now", f"One person is marked at {clock(t)}. What does this person do at that moment?", options,
                    answer, t, [{"label": "", "box": boxes[person][t]}], person, (start, end))
            if split == "actions_small":
                continue

        def earlier(act):
            """Seconds at which the person can be marked, well away from the action; before it if possible."""
            _, start, end, person = act
            usable = [t for t, b in boxes[person].items() if big(b) and alone(person, t)
                      and (t <= start - EARLIER or t >= end + EARLIER)]
            return [t for t in usable if t < start] or usable

        for name, start, end, person in spread([a for a in acts if earlier(a)], rng, PER_ACTION) if short else acts:
            before = earlier((name, start, end, person))
            if not before:
                continue
            middle = (start + end) / 2
            if name in HANDOVER and not short:
                busy = {a[3] for a in acts if a[0] == name and a[1] <= end + EARLIER and a[2] >= start - EARLIER}
                choices = []
                for t in before:
                    others = [p for p, b in boxes.items() if p not in busy and t in b and big(b[t]) and alone(p, t)]
                    choices.append((min(len(others), 3), t, others))
                most = max(c[0] for c in choices)
                if most:
                    _, t, others = rng.choice([c for c in choices if c[0] == most])
                    group = [person, *rng.sample(others, most)]
                    rng.shuffle(group)
                    labels = [str(k + 1) for k in range(len(group))]
                    add("who", f"{len(group)} people are marked at {clock(t)}. Which of them {HANDOVER[name]} at about "
                               f"{clock(middle)}?", [f"Person {k}" for k in labels], group.index(person), t,
                        [{"label": k, "box": boxes[p][t]} for k, p in zip(labels, group)], person, (start, end))
            options, answer = shuffled(rng, ACTIONS[name], wrong_actions(person, start, end))
            t = rng.choice(before)
            add("what", f"One person is marked at {clock(t)}. What does this person do at about {clock(middle)}?", options,
                answer, t, [{"label": "", "box": boxes[person][t]}], person, (start, end))
    return out


def _array(rows):
    import numpy as np
    return np.array(rows, float).reshape(-1, 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("dev", "test", "actions", "actions_small", "actions_dev"), default="test")
    args = parser.parse_args()
    rng = random.Random(0)
    people = [] if args.split.startswith("actions") else chirla_questions("train" if args.split == "dev" else "test", rng)
    questions = people + meva_questions(args.split, rng)
    target = BENCH / f"people_questions_{args.split}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(questions, indent=1), encoding="utf-8")
    for kind in dict.fromkeys(q["kind"] for q in questions):
        rows = [q for q in questions if q["kind"] == kind]
        chance = sum(1 / len(q["options"]) for q in rows) / len(rows)
        print(f"{kind:7} {len(rows):4} questions, {len({q['video'] for q in rows}):3} videos, chance {100 * chance:.0f}%, "
              f"answers at place {dict(sorted(Counter(q['answer'] for q in rows).items()))}")
    print("MEVA per video:", dict(Counter((q["video"], q["kind"]) for q in questions if q["dataset"] == "meva")))
    print("MEVA right actions:", dict(Counter(q["options"][q["answer"]] for q in questions if q["kind"] in ("what", "now"))))


if __name__ == "__main__":
    main()
