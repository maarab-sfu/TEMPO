"""Answer a question about a video from its memory.

Routing:
    person  "what does the woman in blue do in the first 5 minutes?"  -> find the person, tell their story
    object  "what happened to the bag?" / "who took the laptop?"      -> object-history pipeline
    scene   anything else ("what happens after 10:00?", "is there a dog?") -> scene notes + frames
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import shutil
import uuid

import numpy as np

from src.object_history import video as videos
from src.object_history.geometry import box_iou
from src.object_history.scan import PERSON_WORDS, is_person_phrase
from src.video_memory import colors as colours
from src.video_memory import describe as text

UNITS = {"h": 3600, "hr": 3600, "hrs": 3600, "hour": 3600, "hours": 3600, "m": 60, "min": 60, "mins": 60,
         "minute": 60, "minutes": 60, "s": 1, "sec": 1, "secs": 1, "second": 1, "seconds": 1}
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
                "sixty": 60, "a": 1, "an": 1, "half": 0.5}
AMOUNT = r"(\d+(?:\.\d+)?|" + "|".join(NUMBER_WORDS) + r")\s*(hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)\b"
CLOCK = r"(\d{1,2}:\d{2}(?::\d{2})?)"
MOMENT = rf"(?:{CLOCK}|{AMOUNT})"
FEMALE = {"woman", "women", "female", "lady", "ladies", "girl", "girls", "she", "her"}
MALE = {"man", "men", "male", "guy", "guys", "boy", "boys", "gentleman", "he", "him", "his"}
STOP_AFTER = {
    "do", "does", "did", "doing", "done", "go", "goes", "went", "going", "who", "that", "which", "when", "where",
    "why", "how", "what", "while", "during", "throughout", "for", "at", "between", "after", "before", "from",
    "until", "is", "was", "are", "were", "has", "have", "had", "can", "could", "will", "would", "should", "there",
    "here", "then", "and then", "first", "last", "video", "clip", "scene",
}
SUMMARY_WORDS = re.compile(r"\b(summar\w*|overview|describe|what (?:happens|happened|is happening|goes on)|"
                           r"what(?:'s| is) going on|tell me about the (?:video|scene|clip))\b", re.I)
OBJECT_PATTERNS = [
    re.compile(r"\bwhat (?:happened|happens|happen) to (?:the|a|an|my|his|her|their) ([a-z][a-z \-]{1,40}?)\s*(?:\?|$|\b(?:in|during|after|before|between|at|from)\b)", re.I),
    re.compile(r"\bwho (?:took|takes|picked up|picks up|grabbed|grabs|stole|steals|moved|moves|left|leaves|"
               r"dropped|drops|carried|carries|placed|places|put|puts) (?:the|a|an|my|his|her|their) "
               r"([a-z][a-z \-]{1,40}?)\s*(?:\?|$|\b(?:in|during|after|before|between|at|from|on)\b)", re.I),
    re.compile(r"\bwhere (?:is|was|did) (?:the|a|an|my) ([a-z][a-z \-]{1,40}?)(?: go| end up| left)?\s*(?:\?|$)", re.I),
    re.compile(r"\b(?:history|journey) of (?:the|a|an|my) ([a-z][a-z \-]{1,40}?)\s*(?:\?|$)", re.I),
]


# -- understanding the question -----------------------------------------------------------

def _amount(value, unit):
    number = NUMBER_WORDS.get(value.lower()) if not value[0].isdigit() else float(value)
    return float(number) * UNITS[unit.lower()]


def _moment(match_text):
    match_text = match_text.strip()
    if re.fullmatch(CLOCK, match_text):
        parts = [float(p) for p in match_text.split(":")]
        return parts[0] * 60 + parts[1] if len(parts) == 2 else parts[0] * 3600 + parts[1] * 60 + parts[2]
    match = re.fullmatch(AMOUNT, match_text, re.I)
    return _amount(match.group(1), match.group(2)) if match else None


def parse_time_range(question, duration):
    """(start, end, matched text) for phrases like 'first 5 minutes', 'between 2:00 and 4:30', or None."""
    q = question.lower()
    rules = [
        (rf"\b(?:in |during |for |within |over )?(?:the )?first {AMOUNT}(?: of the (?:video|clip|footage))?",
         lambda m: (0.0, _amount(m.group(1), m.group(2)))),
        (rf"\b(?:in |during |for |within |over )?(?:the )?(?:last|final) {AMOUNT}(?: of the (?:video|clip|footage))?",
         lambda m: (duration - _amount(m.group(1), m.group(2)), duration)),
        (rf"\b(?:between|from) {MOMENT} (?:and|to|until|till|-) {MOMENT}",
         lambda m: (_moment(_span(m, 0)), _moment(_span(m, 1)))),
        (rf"\b(?:after|since|from) {MOMENT}", lambda m: (_moment(_span(m, 0)), duration)),
        (rf"\b(?:before|until|by) {MOMENT}", lambda m: (0.0, _moment(_span(m, 0)))),
        (rf"\b(?:at|around|near|about) {MOMENT}", lambda m: (_moment(_span(m, 0)) - 30, _moment(_span(m, 0)) + 30)),
        (r"\b(?:at|in) the (?:beginning|start)(?: of the (?:video|clip))?", lambda m: (0.0, 0.1 * duration)),
        (r"\b(?:at|in|near|towards?) the end(?: of the (?:video|clip))?", lambda m: (0.9 * duration, duration)),
    ]
    for pattern, make in rules:
        match = re.search(pattern, q)
        if match:
            start, end = make(match)
            if start is None or end is None:
                continue
            start, end = max(0.0, start), min(duration, end)
            if end > start:
                return start, end, question[match.start():match.end()]
    return None


def _span(match, number):
    """The text of the number-th moment (clock or amount) inside a match."""
    found = re.findall(MOMENT, match.group(0))
    clock, amount, unit = found[number]
    return clock or f"{amount} {unit}"


def object_phrase(question):
    """The object in 'what happened to the bag' style questions, unless it is a person."""
    for pattern in OBJECT_PATTERNS:
        match = pattern.search(question)
        if match:
            phrase = re.sub(r"\s+", " ", match.group(1)).strip(" -")
            if phrase and not is_person_phrase(phrase):
                return phrase
    return None


def person_phrase(question):
    """'woman wearing blue' from 'what does the woman wearing blue do?' (None if no person is named)."""
    words = re.findall(r"[a-z]+(?:-[a-z]+)?|[?.!,;]", question.lower())
    nouns = PERSON_WORDS - {"people", "someone", "somebody"}
    index = next((i for i, w in enumerate(words) if w in nouns), None)
    if index is None:
        return None
    before = []
    for word in reversed(words[max(0, index - 3):index]):
        if word in {"the", "a", "an", "this", "that", "does", "did", "is", "was", "what", "where", "who", "of",
                    "about", "me", "tell", "describe", "find", "show", "any", "see", "with"} or not word.isalpha():
            break
        before.insert(0, word)
    after = []
    for word in words[index + 1:]:
        if word in STOP_AFTER or not re.match(r"[a-z]", word):
            break
        after.append(word)
    while after and after[-1] in {"and", "a", "an", "the", "with", "in", "wearing"}:
        after.pop()
    return " ".join(before + [words[index]] + after)


def question_gender(phrase):
    words = set(re.findall(r"[a-z]+", (phrase or "").lower()))
    if words & FEMALE:
        return "female"
    if words & MALE:
        return "male"
    return None


def description_gender(description):
    words = re.findall(r"[a-z]+", (description or "").lower())[:12]
    for word in words:
        if word in {"woman", "female", "girl", "lady", "she"}:
            return "female"
        if word in {"man", "male", "boy", "guy", "he"}:
            return "male"
    return None


def route(question):
    """('object', phrase) | ('person', phrase) | ('scene', None)."""
    phrase = object_phrase(question)
    if phrase:
        return "object", phrase
    person = person_phrase(question)
    if person and (len(person.split()) > 1 or re.search(r"\b(the|this|that) " + re.escape(person) + r"\b",
                                                         question.lower())):
        return "person", person
    return "scene", None


# -- the memory as arrays ------------------------------------------------------------------

@dataclass
class Memory:
    folder: Path
    data: dict
    people_clip: np.ndarray
    appearance: np.ndarray
    frames: list
    frames_clip: np.ndarray
    _scan: object = field(default=None, repr=False)

    @property
    def people(self):
        return self.data["people"]

    @property
    def duration(self):
        return self.data["duration"]

    def scan(self):
        if self._scan is None:
            from src.video_memory.build import open_scan

            self._scan = open_scan(self.data)
        return self._scan


def open_memory(folder):
    from src.video_memory.build import load_memory

    data = load_memory(folder)
    if data is None:
        raise FileNotFoundError(f"No finished video memory in {folder}")
    folder = Path(folder)
    return Memory(folder, data, np.load(folder / "people_clip.npy"), np.load(folder / "people_appearance.npy"),
                  json.loads((folder / "frames.json").read_text(encoding="utf-8")), np.load(folder / "frames_clip.npy"))


# -- people ------------------------------------------------------------------------------

SYNONYMS = [
    {"sunglasses", "glasses", "shades", "spectacles"},
    {"newspaper", "paper", "magazine", "book", "reading", "reads", "document"},
    {"backpack", "rucksack", "bag"},
    {"bag", "backpack", "handbag", "purse", "suitcase", "luggage", "tote"},
    {"hoodie", "hooded", "hood", "sweatshirt"},
    {"jacket", "coat", "hoodie", "parka", "blazer"},
    {"shirt", "t-shirt", "tee", "top", "blouse", "sweater"},
    {"phone", "smartphone", "cellphone", "mobile"},
    {"hat", "cap", "beanie"},
    {"striped", "stripes", "stripe", "stripy"},
    {"older", "old", "elderly", "senior", "middle-aged", "aged"},
    {"young", "teen", "teenager", "child", "kid"},
    {"blonde", "blond", "light-colored", "fair"},
    {"pants", "trousers", "jeans", "slacks", "bottoms", "leggings"},
    {"sitting", "seated", "sits", "sit"},
    {"beard", "bearded"},
]
NOT_APPEARANCE = {
    "a", "an", "the", "in", "with", "on", "his", "her", "their", "and", "wearing", "dressed", "who", "is", "of", "by",
    "at", "to", "near", "next", "window", "door", "head", "bench", "wall", "corner", "left", "right", "front", "back",
    "entrance", "counter", "atm", "hair", "colored", "light", "dark", "sitting", "standing", "walking",
} | PERSON_WORDS


def attribute_words(phrase):
    """Appearance words other than colours and person nouns: 'sunglasses', 'newspaper', 'striped'."""
    words = re.findall(r"[a-z]+(?:-[a-z]+)?", (phrase or "").lower())
    colour_words = set(colours.COLOR_WORDS) | {"dark", "light"}
    return [w for w in words if w not in NOT_APPEARANCE and w not in colour_words]


def _mentions(word, tokens):
    options = {word} | set().union(*(group for group in SYNONYMS if word in group))
    return any(token in options or (len(word) > 4 and token.rstrip("s") == word.rstrip("s")) for token in tokens)


def description_match(wanted, description, attributes=()):
    """How well the VLM's description fits: requested colours on the right body part, plus other attributes."""
    if not description or not (wanted or attributes):
        return None
    parts = []
    if wanted:
        said = colours.query_colors(description)
        hits = 0.0
        for part, word in wanted:
            best = 0.0
            for said_part, said_word in said:
                family = colours.FAMILIES.get(said_word, {said_word}) | {said_word}
                if word in family:
                    best = max(best, 1.0 if part == "any" or said_part in (part, "any") else 0.6)
            hits += best
        parts.append(hits / len(wanted))
    if attributes:
        tokens = set(re.findall(r"[a-z]+(?:-[a-z]+)?", description.lower()))
        parts.append(sum(_mentions(word, tokens) for word in attributes) / len(attributes))
    return sum(parts) / len(parts)


def score_people(memory, phrase, window, clip=None):
    """Rank people in the time window by how well they fit the description. Returns [(score, index, parts)]."""
    start, end = window
    wanted = colours.query_colors(phrase)
    attributes = attribute_words(phrase)
    gender = question_gender(phrase)
    candidates = [i for i, p in enumerate(memory.people) if p["first_seen"] <= end and p["last_seen"] >= start]
    if not candidates:
        return []
    clip_scores = {}
    if clip is not None and memory.people_clip.size:
        query = clip.encode_text([f"a photo of a {phrase}"])[0]
        raw = memory.people_clip[candidates] @ query
        spread = raw.std() or 1.0
        for i, value in zip(candidates, raw):
            clip_scores[i] = 1 / (1 + math.exp(-(value - raw.mean()) / spread))
    ranked = []
    for i in candidates:
        person = memory.people[i]
        parts = {"color": colours.color_match(wanted, person.get("colors") or [[], []]),
                 "description": description_match(wanted, person.get("description"), attributes),
                 "clip": clip_scores.get(i)}
        weights = {"color": 0.35, "description": 0.4, "clip": 0.25}
        used = {k: v for k, v in parts.items() if v is not None}
        score = sum(weights[k] * v for k, v in used.items()) / max(1e-6, sum(weights[k] for k in used)) if used else 0.0
        said = description_gender(person.get("description"))
        if gender and said and said != gender:  # small penalty: the VLM often misjudges gender on small crops
            score -= 0.1
            parts["gender_mismatch"] = True
        visible = min(person["last_seen"], end) - max(person["first_seen"], start)
        score += 0.05 * min(1.0, visible / 30)  # a longer view is more reliable
        ranked.append((round(score, 4), i, parts))
    ranked.sort(key=lambda r: -r[0])
    return ranked


def _boxes_at(memory, t, tolerance=0.6):
    """{person index: box} for every tracked person seen within ``tolerance`` seconds of t."""
    out = {}
    for index, person in enumerate(memory.people):
        if person["first_seen"] - tolerance <= t <= person["last_seen"] + tolerance:
            row = min(person["track"], key=lambda r: abs(r[0] - t))
            if abs(row[0] - t) <= tolerance:
                out[index] = row[1:5]
    return out


def verify_people(memory, info, phrase, ranked, segmenter, vlm=None, top=16, views=2, threshold=0.15):
    """Check the best candidates twice: SAM 3.1 must find the phrase on this person (not a neighbour),
    and the VLM must say the person's crop fits the description. Returns {index: {"sam", "vlm"}}."""
    checks = [(index, view) for _, index, _ in ranked[:top] for view in memory.people[index]["views"][:views]]
    size = tuple(memory.data["size"])
    sam, seen = {}, {}
    if segmenter is not None and checks:
        images = dict(videos.iter_frames(info, sorted({info.frame_at(v["t"]) for _, v in checks}), size))
        encoded = {}
        for index, view in checks:
            frame = info.frame_at(view["t"])
            if images.get(frame) is None:
                continue
            if frame not in encoded:
                encoded[frame] = segmenter.detect(segmenter.encode(images[frame]), phrase, threshold, size, 0.25)
            others = _boxes_at(memory, view["t"])
            others[index] = view["box"]
            best = 0.0
            for detection in encoded[frame]:
                overlaps = {i: box_iou(detection.box, box) for i, box in others.items()}
                owner = max(overlaps, key=overlaps.get)
                if owner == index and overlaps[index] >= 0.5:
                    best = max(best, float(detection.score))
            sam.setdefault(index, []).append(best)
    vlm_scores = {}
    if vlm is not None and checks:
        paths = [Path(memory.folder) / "people" / view["crop"] for _, view in checks]
        question = f"Is this a {phrase}?"
        for (index, _), value in zip(checks, vlm.yes_probability_batch(paths, question)):
            vlm_scores.setdefault(index, []).append(value)
    out = {}
    for index in {i for i, _ in checks}:
        values = sorted(sam.get(index, []), reverse=True)[:2]
        out[index] = {"sam": round(float(np.mean(values)), 4) if values else None,
                      "vlm": round(float(np.mean(vlm_scores[index])), 4) if index in vlm_scores else None}
    return out


def combined_score(text_score, check):
    """Text match from the memory, plus SAM and VLM checks when they ran."""
    parts = [(0.3, text_score)]
    if check:
        parts += [(0.35, check[k]) for k in ("sam", "vlm") if check.get(k) is not None]
    total = sum(w for w, _ in parts)
    return sum(w * v for w, v in parts) / total if check else 0.3 * text_score


def _coexist(a, b, max_overlap=2.0, same_iou=0.4):
    """True when two tracks show different people at the same time.

    Overlapping tracks whose boxes coincide are duplicates of one person (e.g. a full-body and a
    half-body detection), so they do not count as coexisting.
    """
    start, end = max(a["first_seen"], b["first_seen"]), min(a["last_seen"], b["last_seen"])
    if end - start <= max_overlap:
        return False
    rows_b = {round(r[0]): r[1:5] for r in b["track"] if start <= r[0] <= end}
    shared = [box_iou(r[1:5], rows_b[round(r[0])]) for r in a["track"] if round(r[0]) in rows_b]
    return not shared or float(np.mean(shared)) < same_iou


def group_fragments(memory, seed, ranked, scores, min_ratio=0.75, min_similarity=0.45):
    """The seed track plus other strongly matching tracks that look like a group member and never
    coexist with one. Clothing similarity is loose (lighting changes across a room); the match to
    the description, checked by SAM and the VLM, does most of the work."""
    group = [seed]
    for score, index, _ in sorted(ranked, key=lambda r: -scores.get(r[1], r[0])):
        if index == seed or scores.get(index, score) < min_ratio * scores[seed]:
            continue
        similar = max(float(memory.appearance[index] @ memory.appearance[g]) for g in group)
        if similar < min_similarity:
            continue
        if not any(_coexist(memory.people[index], memory.people[g]) for g in group):
            group.append(index)
    return sorted(group, key=lambda i: memory.people[i]["first_seen"])


def _visible_spans(memory, group, window):
    spans = []
    for index in group:
        person = memory.people[index]
        start, end = max(person["first_seen"], window[0]), min(person["last_seen"], window[1])
        if end >= start:
            spans.append((start, end, index))
    return sorted(spans)


def _rows(person, start, end):
    return [r for r in person["track"] if start - 0.5 <= r[0] <= end + 0.5]


def movement(person, start, end):
    """'stays in one place', 'walks to the right and toward the camera', ... from the track geometry."""
    rows = _rows(person, start, end)
    if len(rows) < 2:
        return "is seen briefly"
    height = float(np.median([r[4] - r[2] for r in rows])) or 1.0
    feet = np.array([((r[1] + r[3]) / 2, r[4]) for r in rows])
    path = float(np.linalg.norm(np.diff(feet, axis=0), axis=1).sum()) / height
    net = (feet[-1] - feet[0]) / height
    span = max(1e-6, rows[-1][0] - rows[0][0])
    still = sum(min(s["end"], end) - max(s["start"], start) for s in person.get("stops", [])
                if s["start"] < end and s["end"] > start)
    if still >= 0.6 * span or path < 1.0:
        return "stays in one place"
    parts = []
    if abs(net[0]) >= 1.5:
        parts.append("to the right" if net[0] > 0 else "to the left")
    first, last = rows[0][4] - rows[0][2], rows[-1][4] - rows[-1][2]
    if last > 1.25 * first:
        parts.append("toward the camera")
    elif last < 0.8 * first:
        parts.append("away from the camera")
    text_ = "walks " + " and ".join(parts) if parts else "moves around"
    return text_ + (", stopping for a while" if still >= 0.25 * span else "")


def _telling_moment(person, start, end):
    """The most telling moment of a stretch: the middle of its longest stop, else its middle."""
    rows = _rows(person, start, end) or person["track"]
    stops = [s for s in person.get("stops", []) if s["start"] < end and s["end"] > start]
    target = ((lambda s: (s["start"] + s["end"]) / 2)(max(stops, key=lambda s: s["end"] - s["start"]))
              if stops else (start + end) / 2)
    row = min(rows, key=lambda r: abs(r[0] - target))
    return row[0], row[1:5]


def context_view(image, box, min_side=360):
    """The person outlined in red, in a crop large enough to show what they do and where."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    side = max(min_side, 2.2 * (y2 - y1))
    half_w, half_h = min(width, 1.5 * side) / 2, min(height, side) / 2
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left, top = int(min(max(0, cx - half_w), width - 2 * half_w)), int(min(max(0, cy - half_h), height - 2 * half_h))
    marked = text.boxed(image, box)
    return marked[top:top + int(2 * half_h), left:left + int(2 * half_w)]


def narrate_person(memory, info, question, phrase, group, window, vlm, run_dir, seed=None, max_moments=8):
    """A timeline (one line per stretch the person was tracked) and a short written answer."""
    size = tuple(memory.data["size"])
    spans = _visible_spans(memory, group, window)
    captioned = sorted(sorted(spans, key=lambda s: s[0] - s[1])[:max_moments])  # longest stretches
    moments = {(s, i): _telling_moment(memory.people[i], s, e) for s, e, i in captioned}
    images = dict(videos.iter_frames(info, sorted({info.frame_at(t) for t, _ in moments.values()}), size))
    evidence, views = [], []
    for number, ((start, index), (t, box)) in enumerate(sorted(moments.items()), start=1):
        image = images.get(info.frame_at(t))
        if image is None:
            continue
        name = f"moment_{number:02d}.jpg"
        shown = text.boxed(image, box)
        width = min(960, size[0])
        videos.write_jpeg(run_dir / name, videos.resize(shown, (width, round(width * size[1] / size[0]))), 85)
        views.append(text.to_pil(context_view(image, box)))
        evidence.append({"t": round(t, 2), "time": text.clock(t), "person": memory.people[index]["id"],
                         "box": [round(v, 1) for v in box], "image": name, "span": start})
    if vlm is not None and views:
        for item, caption in zip(evidence, vlm.answer_images_batch(views, text.ACTION_PROMPT, 60, text.SYSTEM)):
            item["caption"] = text.clean_caption(caption)
    caption_of = {item["span"]: item for item in evidence}

    facts = []
    for number, (start, end, index) in enumerate(spans):
        person = memory.people[index]
        arrive = (f"comes in from the {person['enters']}" if person.get("enters") and person["first_seen"] >= window[0]
                  else "already in view" if person["first_seen"] < window[0] + 1
                  else "first seen" if number == 0 else "seen again")
        leave = (f"leaves at the {person['leaves']} edge" if person.get("leaves") and person["last_seen"] <= window[1]
                 else "still in view" if person["last_seen"] > window[1] - 1 else "then lost from view")
        line = f"{text.clock(start)}-{text.clock(end)}: {arrive}; {movement(person, start, end)}; {leave}."
        item = caption_of.get(start)
        if item and item.get("caption"):
            line += f" At {item['time']}: {item['caption']}"
        facts.append(line)
        if number + 1 < len(spans) and spans[number + 1][0] - end > 2:
            facts.append(f"{text.clock(end)}-{text.clock(spans[number + 1][0])}: not tracked (hidden, or out of view).")
    seed = group[0] if seed is None else seed
    label = memory.people[seed].get("label") or phrase
    answer = None
    if vlm is not None and facts:
        prompt = (f"Question about a video: {question}\n"
                  f"The person asked about ({label}) was tracked in these stretches:\n- " + "\n- ".join(facts)
                  + "\n\nAnswer the question in two to four sentences, in time order, like someone who watched the "
                    "video. Use only the timeline: do not add places, objects or actions it does not mention.")
        answer = text.clean(vlm.answer_text(prompt, max_new_tokens=200), 1500)
    if not answer:
        answer = f"I found {label}. " + " ".join(facts)
    return answer, facts, evidence


def answer_person(memory, info, question, phrase, window, models, run_dir, verify=True):
    clip = models.get("clip")
    ranked = score_people(memory, phrase, window, clip)
    if not ranked:
        return {"status": "not_found", "answer": f"Nobody is visible between {text.clock(window[0])} and "
                                                 f"{text.clock(window[1])}.", "candidates": []}
    scores = {index: score for score, index, _ in ranked}
    verified = {}
    if verify:
        verified = verify_people(memory, info, phrase, ranked, models.get("segmenter"), models.get("vlm"))
        scores = {index: combined_score(score, verified.get(index)) for index, score in scores.items()}
    seed = max(scores, key=scores.get)
    check = verified.get(seed) or {}
    if verified and (check.get("sam") or 0.0) < 0.15 and (check.get("vlm") or 0.0) < 0.3:
        candidates = _candidates(memory, ranked, scores, verified, run_dir)
        return {"status": "not_found", "candidates": candidates,
                "answer": (f"I could not find a {phrase} between {text.clock(window[0])} and "
                           f"{text.clock(window[1])}. Try describing their clothing differently.")}
    return _story(memory, info, question, phrase, seed, ranked, scores, verified, window, models, run_dir)


def _story(memory, info, question, phrase, seed, ranked, scores, verified, window, models, run_dir):
    group = group_fragments(memory, seed, ranked, scores)
    answer, facts, evidence = narrate_person(memory, info, question, phrase, group, window, models.get("vlm"), run_dir,
                                             seed=seed)
    crop = _copy_crop(memory, seed, run_dir)
    return {"status": "answered", "answer": answer, "facts": facts, "evidence": evidence,
            "person": {"id": memory.people[seed]["id"], "label": memory.people[seed].get("label"),
                       "description": memory.people[seed].get("description"),
                       "tracks": [memory.people[i]["id"] for i in group], "crop": crop},
            "candidates": _candidates(memory, ranked, scores, verified, run_dir)}


def _copy_crop(memory, index, run_dir):
    name = memory.people[index]["views"][0]["crop"]
    source = Path(memory.folder) / "people" / name
    if source.is_file():
        shutil.copyfile(source, Path(run_dir) / name)
    return name


def _candidates(memory, ranked, scores, verified, run_dir, limit=8):
    out = []
    for score, index, parts in sorted(ranked, key=lambda r: -scores.get(r[1], r[0]))[:limit]:
        person = memory.people[index]
        out.append({"id": person["id"], "score": round(scores.get(index, score), 3), "match": parts,
                    "verified": verified.get(index),
                    "first_seen": person["first_seen"], "last_seen": person["last_seen"],
                    "label": person.get("label"), "crop": _copy_crop(memory, index, run_dir)})
    return out


def ask_about_person(memory, question, person_id, models, run_root=None):
    """Tell the story of one person chosen by id (e.g. the user picked another candidate)."""
    if not isinstance(memory, Memory):
        memory = open_memory(memory)
    index = next((i for i, p in enumerate(memory.people) if p["id"] == person_id), None)
    if index is None:
        raise ValueError(f"Person #{person_id} is not in this video's memory.")
    info = videos.probe(memory.data["video"])
    found = parse_time_range(question, memory.duration)
    window = (found[0], found[1]) if found else (0.0, memory.duration)
    run_dir = Path(run_root or memory.folder / "runs") / uuid.uuid4().hex[:12]
    run_dir.mkdir(parents=True, exist_ok=True)
    phrase = memory.people[index].get("label") or "person"
    ranked = score_people(memory, phrase, (0.0, memory.duration), models.get("clip"))
    scores = {i: s for s, i, _ in ranked}
    scores[index] = max(scores.values(), default=1.0) + 1.0
    result = _story(memory, info, question, phrase, index, ranked, scores, {}, window, models, run_dir)
    result = {"question": question, "route": "person", "phrase": phrase,
              "window": [round(window[0], 2), round(window[1], 2)], "window_text": found[2] if found else None,
              "run_id": run_dir.name, "run_dir": str(run_dir), **result}
    (run_dir / "answer.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    return result


# -- scenes ------------------------------------------------------------------------------

def _spread(times, scores, count, min_gap):
    order = np.argsort(-scores)
    chosen = []
    for position in order:
        if all(abs(times[position] - times[c]) >= min_gap for c in chosen):
            chosen.append(int(position))
        if len(chosen) == count:
            break
    return sorted(chosen, key=lambda p: times[p])


def answer_scene(memory, question, window, models, run_dir, frames=6, options=None):
    """Summaries for 'what happens' questions; CLIP-retrieved frames plus notes for specific ones."""
    start, end = window
    scenes = [s for s in memory.data["scenes"] if start <= s["t"] <= end]
    minutes = [m for m in memory.data["minutes"] if m["end"] > start and m["start"] < end]
    vlm = models.get("vlm")
    whole = (end - start) >= 0.95 * memory.duration
    if SUMMARY_WORDS.search(question) and options is None:
        if whole:
            notes = [f"Overall: {memory.data.get('summary') or ''}"] + [
                f"[{text.clock(m['start'])}-{text.clock(m['end'])}] {m['summary']}" for m in minutes]
        elif end - start <= 360:
            notes = text.window_notes(scenes, [p for p in memory.people if p["duration"] >= 10 and p.get("label")],
                                      start, end, limit=60)
        else:
            notes = [f"[{text.clock(m['start'])}-{text.clock(m['end'])}] {m['summary']}" for m in minutes]
        prompt = (f"Notes about a video between {text.clock(start)} and {text.clock(end)}:\n" + "\n".join(notes)
                  + f"\n\nQuestion: {question}\nAnswer in a short paragraph, in time order, using only the notes.")
        answer = text.clean(vlm.answer_text(prompt, max_new_tokens=300), 2500)
        return {"status": "answered", "answer": answer, "notes": notes,
                "evidence": _scene_evidence(memory, scenes, 6, run_dir)}

    # Specific question: find the best-matching frames, then let the VLM look at them with nearby notes.
    times = np.array([f["t"] for f in memory.frames])
    inside = np.where((times >= start) & (times <= end))[0]
    if inside.size == 0:
        return {"status": "not_found", "answer": "That part of the video was not indexed."}
    clip = models.get("clip")
    query = question if options is None else question + " " + " ".join(options)
    similarity = memory.frames_clip[inside] @ clip.encode_text([query[:300]])[0]
    chosen = inside[_spread(times[inside], similarity, frames, max(2.0, (end - start) / (4 * frames)))]
    scan = memory.scan()
    picks = []
    for position in chosen:
        sample = scan.nearest(float(times[position]))
        picks.append({"image_path": str(scan.image_path(sample)), "timestamp": float(sample.t)})
    context = []
    for pick in picks:
        nearest = min(memory.data["scenes"], key=lambda s: abs(s["t"] - pick["timestamp"]), default=None)
        if nearest:
            context.append(f"[{text.clock(nearest['t'])}] {nearest['caption']}")
    overview = memory.data.get("summary") or ""
    prompt = (f"Video overview: {overview}\nNotes near the frames: " + " ".join(dict.fromkeys(context))
              + f"\nQuestion: {question}")
    if options is not None:
        prompt += "\nOptions:\n" + "\n".join(options) + "\nAnswer with the option's letter only."
    answer = vlm.answer_video_frames(picks, prompt, max_new_tokens=16 if options is not None else 200)
    evidence = []
    for number, pick in enumerate(picks, start=1):
        name = f"frame_{number:02d}.jpg"
        shutil.copyfile(pick["image_path"], run_dir / name)
        evidence.append({"t": round(pick["timestamp"], 2), "time": text.clock(pick["timestamp"]), "image": name})
    return {"status": "answered", "answer": text.clean(answer, 2500), "notes": list(dict.fromkeys(context)),
            "evidence": evidence}


def _scene_evidence(memory, scenes, limit, run_dir):
    if not scenes:
        return []
    step = max(1, len(scenes) // limit)
    out = []
    for number, scene in enumerate(scenes[::step][:limit], start=1):
        name = f"scene_{number:02d}.jpg"
        shutil.copyfile(Path(memory.folder) / scene["image"], Path(run_dir) / name)
        out.append({"t": scene["t"], "time": text.clock(scene["t"]), "caption": scene["caption"], "image": name})
    return out


def answer_choice(memory, question, options, models, frames=8, minute_limit=60):
    """Multiple-choice answer from the whole memory: overview, per-minute notes and retrieved frames."""
    if not isinstance(memory, Memory):
        memory = open_memory(memory)
    minutes = memory.data["minutes"]
    if len(minutes) > minute_limit:  # keep the prompt bounded for very long videos
        step = len(minutes) / minute_limit
        minutes = [minutes[int(i * step)] for i in range(minute_limit)]
    notes = "\n".join(f"[{text.clock(m['start'])}] {m['summary']}" for m in minutes)
    times = np.array([f["t"] for f in memory.frames])
    clip = models.get("clip")
    query = clip.encode_text([(question + " " + " ".join(options))[:300]])[0]
    similarity = memory.frames_clip @ query
    chosen = _spread(times, similarity, frames, max(2.0, memory.duration / (4 * frames)))
    scan = memory.scan()
    picks = []
    for position in chosen:
        sample = scan.nearest(float(times[position]))
        picks.append({"image_path": str(scan.image_path(sample)), "timestamp": float(sample.t)})
    prompt = (f"Overview of the whole video: {memory.data.get('summary') or ''}\n"
              f"Notes for each minute:\n{notes}\n\n"
              f"Question: {question}\nOptions:\n" + "\n".join(options)
              + "\nUse the notes and the frames. Answer with the option's letter only.")
    raw = models.get("vlm").answer_video_frames(picks, prompt, max_new_tokens=8)
    return option_letter(raw), raw, [p["timestamp"] for p in picks]


def option_letter(raw):
    match = re.search(r"\b([A-D])\b", raw or "") or re.search(r"([A-D])", raw or "")
    return match.group(1) if match else None


# -- entry point ---------------------------------------------------------------------------

def ask(memory, question, models, run_root=None, object_runner=None):
    """Answer ``question`` from ``memory`` (a Memory or a memory folder)."""
    if not isinstance(memory, Memory):
        memory = open_memory(memory)
    info = videos.probe(memory.data["video"])
    found = parse_time_range(question, memory.duration)
    window = (found[0], found[1]) if found else (0.0, memory.duration)
    kind, phrase = route(question.replace(found[2], " ") if found else question)
    run_dir = Path(run_root or memory.folder / "runs") / uuid.uuid4().hex[:12]
    run_dir.mkdir(parents=True, exist_ok=True)
    base = {"question": question, "route": kind, "phrase": phrase, "window": [round(window[0], 2), round(window[1], 2)],
            "window_text": found[2] if found else None, "run_id": run_dir.name, "run_dir": str(run_dir)}
    if kind == "object":
        if object_runner is None:
            return {**base, "status": "needs_object_history", "answer": f"Tracing the {phrase} through the video."}
        result = object_runner(phrase, question)
        return {**base, **result, "route": "object"}
    if kind == "person":
        result = answer_person(memory, info, question, phrase, window, models, run_dir)
    else:
        result = answer_scene(memory, question, window, models, run_dir)
    result = {**base, **result}
    (run_dir / "answer.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    return result
