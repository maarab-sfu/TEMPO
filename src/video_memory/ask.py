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
from src.video_memory import actions
from src.video_memory import colors as colours
from src.video_memory import describe as text
from src.video_memory import looks as details
from src.video_memory import presence
from src.video_memory.people import stretches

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
PRONOUNS = re.compile(r"\b(he|she|him|his|her|hers)\b", re.I)
TIMELINE_WORDS = re.compile(r"\b(when|what times?|time ?stamps?|time ?line|step by step|exact times?)\b", re.I)
STOP_AFTER = {
    "do", "does", "did", "doing", "done", "go", "goes", "went", "going", "who", "that", "which", "when", "where",
    "why", "how", "what", "while", "during", "throughout", "for", "at", "between", "after", "before", "from",
    "until", "is", "was", "are", "were", "has", "have", "had", "can", "could", "will", "would", "should", "there",
    "here", "then", "and then", "first", "last", "video", "clip", "scene",
    # "what does the kid pick up": the verb is the question, not part of who is meant
    "pick", "put", "play", "hold", "carry", "wear", "eat", "drink", "take", "give", "throw", "look", "read", "talk",
    "say", "use", "touch", "move", "run", "walk", "leave", "come", "sit", "stand", "get", "find", "open", "close",
    "see", "want", "make", "push", "pull", "drop", "bring", "keep", "start", "stop", "turn", "enter", "exit",
    "s", "hand", "hands",
}
# Words of a question that the tracked timeline answers. Any other word asks for something to be looked at.
TIMELINE_QUESTION = set("""
    a about activity activities again all an and appear appeared appears arrive arrives arrived as at back be been before
    after between by can come comes coming came clip could describe did do does doing done down during each end enter enters
    entered entering every everything exact exit exits first for from full get gets getting give go goes going good had
    happen happened happens has have he her here him his hour hours how i in is it last leave leaves leaving left long me
    min mins minute minutes moment much now of off on once one out over please s scene sec second seconds secs see she
    show sit sits sitting so stand standing stands start step story tell that the their them then there they this through
    throughout till time times timeline timestamp timestamps to until up us video walk walking walks was well were what
    when where which while whole with would you your
""".split())
TELL_ALL = re.compile(r"\bwhat\b[^,.?]*\b(?:do|doing|happens)\b(?! with)|\bdescribe\b|\bstory\b", re.I)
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


def asked_second(question):
    """The second of "what does he do at 1:48?", or None."""
    match = re.search(rf"\b(?:at|around|near|about) {MOMENT}", question.lower())
    return _moment(_span(match, 0)) if match else None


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


_LIST_WORDS = set(colours.COLOR_WORDS) | {"dark", "light", "and", "with", "wearing"}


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
                    "about", "me", "tell", "describe", "find", "show", "any", "see", "with", "in", "on", "at", "are",
                    "were", "do", "has", "by", "and"} or not word.isalpha():
            break
        before.insert(0, word)
    after = []
    rest = words[index + 1:]
    # "what is the boy holding?" asks; "what is the boy holding a ball doing?" describes.
    asks = set(words[:index]) & {"is", "are", "was", "were"} and "doing" not in words
    for position, word in enumerate(rest):
        if word == "," and position + 1 < len(rest) and rest[position + 1] in _LIST_WORDS:
            continue  # "in a black jacket, black cap and blue jeans"
        if word in STOP_AFTER or not re.match(r"[a-z]", word):
            break
        if asks and word.endswith("ing") and word != "wearing":
            break
        after.append(word)
    # "is the man in view?", "was she seen again?": whether they are there, not what they look like
    while after and after[-1] in {"and", "a", "an", "the", "with", "in", "wearing", "view", "sight", "seen", "again", "visible",
                                  "present", "still", "back", "ever"}:
        after.pop()
    return " ".join(before + [words[index]] + after)


def needs_a_look(question, phrase):
    """Is this about something to be seen ("what is in her hands?") rather than about coming, going and staying?"""
    rest = question.lower().replace("\u2019", "'")
    if re.match(r"\s*(is|are|was|were|has|have|does|do|did)\b", rest) and "doing" not in rest:
        return True  # yes or no: "is the kid wearing shoes?"
    if phrase:
        rest = re.sub(r"\W+".join(map(re.escape, re.findall(r"[a-z-]+", phrase.lower()))), " ", rest, count=1)
    words = re.findall(r"[a-z]+", rest)
    return any(w not in TIMELINE_QUESTION and w not in PERSON_WORDS and w not in NUMBER_WORDS for w in words)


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
    if person and (len(person.split()) > 1 or re.search(
            rf"\b(the|this|that) {re.escape(person)}\b|\b{re.escape(person)}(['\u2019]s|s?['\u2019]? hands?)\b",
            question.lower())):
        return "person", person
    pronoun = None if person else PRONOUNS.search(question)
    if pronoun:  # "what does he do?": whoever was talked about, or ask who is meant
        return "person", "she" if pronoun.group(1).lower() in FEMALE | {"hers"} else "he"
    return "scene", None


# -- the memory as arrays ------------------------------------------------------------------

@dataclass
class Memory:
    folder: Path
    data: dict
    people_clip: np.ndarray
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
    return Memory(folder, data, np.load(folder / "people_clip.npy"),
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


def _fit(found):
    """One number for {detail: 0..1}. A missing detail weighs as much as all the others together."""
    return 0.5 * (min(found.values()) + sum(found.values()) / len(found)) if found else None


def score_people(memory, phrase, window, clip=None):
    """Rank people in the time window by how well they fit the description.

    Returns [(score, index, parts)], one row per person: ``index`` is their best-matching track and
    ``parts["tracks"]`` lists their tracks, best match first.
    """
    start, end = window
    wanted = colours.query_colors(phrase)
    attributes = attribute_words(phrase)
    gender = question_gender(phrase)
    candidates = [i for i, p in enumerate(memory.people) if p["first_seen"] <= end and p["last_seen"] >= start]
    # A glimpse shows too little to choose somebody by; it only adds to the story of a person found otherwise.
    candidates = [i for i in candidates if not memory.people[i].get("glimpse")] or candidates
    if not candidates:
        return []
    clip_scores = {}
    if clip is not None and memory.people_clip.size:
        query = clip.encode_text([f"a photo of a {phrase}"])[0]
        raw = memory.people_clip[candidates] @ query
        spread = raw.std() or 1.0
        for i, value in zip(candidates, raw):
            clip_scores[i] = 1 / (1 + math.exp(-(value - raw.mean()) / spread))
    fits = details.match(details.asked_details(phrase), details.of_people(memory.people))
    ranked = []
    for i in candidates:
        person = memory.people[i]
        parts = {"color": colours.color_match(wanted, person.get("colors") or [[], []]),
                 "description": description_match(wanted, person.get("description"), attributes),
                 "clip": clip_scores.get(i), "looks": _fit(fits.get(person["identity"]))}
        weights = {"color": 0.35, "description": 0.4, "clip": 0.25, "looks": 0.5}
        used = {k: v for k, v in parts.items() if v is not None}
        score = sum(weights[k] * v for k, v in used.items()) / max(1e-6, sum(weights[k] for k in used)) if used else 0.0
        said = description_gender(person.get("description"))
        if gender and said and said != gender:  # small penalty: the VLM often misjudges gender on small crops
            score -= 0.1
            parts["gender_mismatch"] = True
        visible = min(person["last_seen"], end) - max(person["first_seen"], start)
        score += 0.05 * min(1.0, visible / 30)  # a longer view is more reliable
        ranked.append((score, i, parts))
    # One row per person. Their typical track counts as much as the best one, so that people with many
    # tracks do not win by having more chances.
    by_identity = {}
    for row in ranked:
        by_identity.setdefault(memory.people[row[1]]["identity"], []).append(row)
    out = []
    for rows in by_identity.values():
        rows.sort(key=lambda r: -r[0])
        best = rows[0]
        typical = np.average([r[0] for r in rows], weights=[memory.people[r[1]]["observations"] for r in rows])
        out.append((round(float(0.5 * best[0] + 0.5 * typical), 4), best[1],
                    {**best[2], "tracks": [r[1] for r in rows],
                     "details": fits.get(memory.people[best[1]]["identity"])}))
    out.sort(key=lambda r: -r[0])
    return out


def _boxes_at(memory, t, tolerance=0.6):
    """{person index: box} for every tracked person seen within ``tolerance`` seconds of t."""
    out = {}
    for index, person in enumerate(memory.people):
        if person["first_seen"] - tolerance <= t <= person["last_seen"] + tolerance:
            row = min(person["track"], key=lambda r: abs(r[0] - t))
            if abs(row[0] - t) <= tolerance:
                out[index] = row[1:5]
    return out


def verify_people(memory, info, phrase, ranked, segmenter, vlm=None, top=12, tracks=3, views=2, threshold=0.15):
    """Check the best candidates twice: SAM 3.1 must find the phrase on this person (not a neighbour),
    and the VLM must say the person's crop fits the description. Returns {index: {"sam", "vlm"}}.

    Views come from several of the person's tracks, and the clearest ones count: one track may show
    only their back or a blurred corner."""
    checks = [(index, view) for _, index, parts in ranked[:top] for track in parts.get("tracks", [index])[:tracks]
              for view in memory.people[track]["views"][:views]]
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
                same = memory.people[owner]["identity"] == memory.people[index]["identity"]
                if same and overlaps[index] >= 0.5:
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
        found, agreed = (sorted(s.get(index, []), reverse=True) for s in (sam, vlm_scores))
        out[index] = {"sam": round(float(np.mean(found[:2])), 4) if found else None,
                      "vlm": round(float(np.mean(agreed[:3])), 4) if agreed else None}
    return out


def combined_score(text_score, check, looks=None):
    """Text match from the memory, plus SAM and VLM checks when they ran, plus the asked-for details."""
    parts = [(0.3, text_score)] + ([(0.35, looks)] if looks is not None else [])
    if check:
        parts += [(0.35, check[k]) for k in ("sam", "vlm") if check.get(k) is not None]
    total = sum(w for w, _ in parts)
    return sum(w * v for w, v in parts) / total if check else 0.3 * text_score


def pieces_of(memory, index, window=None):
    """Indices of every track of the same person (within the window), in time order."""
    identity = memory.people[index]["identity"]
    return [i for i, p in enumerate(memory.people) if p["identity"] == identity
            and (window is None or (p["first_seen"] <= window[1] and p["last_seen"] >= window[0]))]


def _rows(person, start, end):
    return [r for r in person["track"] if start - 0.5 <= r[0] <= end + 0.5]


def phases(stretch, limit=10):
    """Split a stretch into staying somewhere and moving on: [(start, end)], at most ``limit`` of them."""
    stays = []
    for stop in stretch["stops"]:
        x, y = (stop["box"][0] + stop["box"][2]) / 2, stop["box"][3]
        height = max(1.0, stop["box"][3] - stop["box"][1])
        if stays and stop["start"] - stays[-1]["end"] <= 8 and math.dist((x, y), stays[-1]["at"]) < 0.6 * height:
            stays[-1]["end"] = stop["end"]  # only shifted on the spot
        else:
            stays.append({"start": stop["start"], "end": stop["end"], "at": (x, y)})
    start, end = stretch["first_seen"], stretch["last_seen"]
    out = [(start, end)]
    for shortest in (15, 30, 60, 120, 300):
        out, now = [], start
        for stay in (s for s in stays if s["end"] - s["start"] >= shortest):
            if stay["start"] - now >= 4:
                out.append((now, stay["start"]))
                now = stay["start"]
            out.append((now, stay["end"]))
            now = stay["end"]
        if end - now >= 4 or not out:
            out.append((now, end))
        else:
            out[-1] = (out[-1][0], end)
        if len(out) <= limit:
            break
    return out if len(out) <= limit else [(start, end)]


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
    stops = [{"start": max(s["start"], start), "end": min(s["end"], end)} for s in person.get("stops", [])
             if s["start"] < end and s["end"] > start]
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


SITTING = "Is this person sitting down?"


def _sitting_looks(memory, info, wanted, vlm, batch=12):
    """{time: P(sitting)} for [(time, box)], from the VLM looking at each crop."""
    frames, crops = {}, {}
    for t, box in wanted:
        frames.setdefault(info.frame_at(t), []).append((t, box))
    for frame, image in videos.iter_frames(info, sorted(frames), tuple(memory.data["size"])):
        for t, box in frames[frame]:
            crop = text.to_pil(text.person_crop(image, box))
            crop.thumbnail((448, 448))
            crops[t] = crop
    times, values = sorted(crops), []
    for start in range(0, len(times), batch):
        values += vlm.yes_probability_batch([crops[t] for t in times[start:start + batch]], SITTING)
    return dict(zip(times, values))


def sitting_runs(rows, sit=0.6, rise=0.35):
    """[(first, last)] sitting looks in [(time, P(sitting))]. The median of three looks ignores a single odd
    one, and unclear looks (between ``rise`` and ``sit``) do not change the posture."""
    runs, sitting = [], False
    for i, (t, _) in enumerate(rows):
        value = float(np.median([v for _, v in rows[max(0, i - 1):i + 2]]))
        if value >= sit and not sitting:
            runs.append([t, t])
            sitting = True
        elif value < rise:
            sitting = False
        if sitting:
            runs[-1][1] = t
    return [tuple(r) for r in runs]


def sitting_spans(memory, info, visible, vlm, max_checks=72, min_step=3.0, shortest=3.0):
    """[(start, end)] where the person sits, and {time: P(sitting)}: regular looks, then one look per
    second around each change to find when it happens."""
    step = max(min_step, sum(s["last_seen"] - s["first_seen"] for s in visible) / max_checks)
    wanted = []
    for stretch in visible:
        due = -math.inf
        for row in stretch["track"]:
            if row[0] >= due or row is stretch["track"][-1]:
                wanted.append((row[0], row[1:5]))
                due = row[0] + step
    looks = _sitting_looks(memory, info, wanted, vlm)

    def runs():
        return [(stretch, *run) for stretch in visible for run in
                sitting_runs([(t, looks[t]) for t in sorted(looks)
                              if stretch["first_seen"] <= t <= stretch["last_seen"]])]

    closer = {row[0]: row[1:5] for stretch, start, end in runs() for row in stretch["track"]
              if row[0] not in looks and (start - 1.5 * step <= row[0] < start or end < row[0] <= end + 1.5 * step)}
    if closer and len(closer) <= 150:
        looks.update(_sitting_looks(memory, info, sorted(closer.items()), vlm))
    found = [(stretch, start, end) for stretch, start, end in runs() if end - start >= shortest]
    return _really_rises(found), looks


def _really_rises(runs, taller=1.15, overlap=0.6):
    """[(start, end)] of sitting. Two spans become one when the person's outline in between neither
    moved nor grew: they never got up, the looks in between were just unclear."""
    def outline(track, start, end):
        rows = [r[1:5] for r in track if start <= r[0] <= end]
        return np.median(rows, axis=0) if rows else None

    out = []
    for stretch, start, end in runs:
        if out and out[-1][0] is stretch:
            last = out[-1]
            sat, between = outline(stretch["track"], last[1], last[2]), outline(stretch["track"], last[2] + 0.5, start - 0.5)
            if between is None or (box_iou(sat, between) >= overlap
                                   and between[3] - between[1] < taller * (sat[3] - sat[1])):
                last[2] = end
                continue
        out.append([stretch, start, end])
    return [(start, end) for _, start, end in out]


def posture_phases(stretch, limit, sits):
    """[(start, end, sitting)]: sitting spans, and the standing and walking in between."""
    start, end = stretch["first_seen"], stretch["last_seen"]
    inside = [(max(a, start), min(b, end)) for a, b in sits if a < end and b > start]
    out, now = [], start
    for a, b in [*inside, (end, end)]:
        if a - now >= (2 if inside else 4) or (a == b and not out):
            between = {**stretch, "first_seen": now, "last_seen": a,
                       "stops": [{**s, "start": max(s["start"], now), "end": min(s["end"], a)}
                                 for s in stretch["stops"] if s["start"] < a and s["end"] > now]}
            parts = phases(between, max(2, limit - len(inside)))
            if out and len(parts) > 1 and parts[0][1] - parts[0][0] < 15:  # getting up is not a phase of its own
                parts = [(parts[0][0], parts[1][1]), *parts[2:]]
            out += [(p, q, False) for p, q in parts]
        elif out:
            out[-1] = (out[-1][0], a, out[-1][2])
        else:
            a = now  # sits (almost) from the start
        if b > a:
            out.append((a, b, True))
        now = b
    return out


def _looks_per_phase(phases_, total, seconds=8.0):
    """How many moments to look at in each phase: one, and more for long phases while there are looks left."""
    counts = [1] * len(phases_)
    while phases_ and sum(counts) < total:
        shares = [(end - start) / (n + 1) for (start, end, _), n in zip(phases_, counts)]
        longest = int(np.argmax(shares))
        if shares[longest] < seconds:
            break
        counts[longest] += 1
    return counts


def look_for_answer(memory, info, question, seed, window, vlm, run_dir, looks=48, best=8, unclear=0.2):
    """Answer a question about something visible ("what is in his hands?") by looking for it.

    Looks at the person all through the window, ranks the moments by how clearly they show the
    answer, and reads the best ones together. Returns (answer, evidence).
    """
    size = tuple(memory.data["size"])
    rows = [row for stretch in stretches([memory.people[i] for i in pieces_of(memory, seed, window)], size, window)
            for row in stretch["track"]]
    if not rows:
        return None, []
    rows = [rows[i] for i in sorted(set(np.linspace(0, len(rows) - 1, min(looks, len(rows))).round().astype(int)))]
    frames = {}
    for row in rows:
        frames.setdefault(info.frame_at(row[0]), []).append(row)
    seen = []
    for frame, image in videos.iter_frames(info, sorted(frames), size):
        seen += [(row, context_view(image, row[1:5]), text.boxed(image, row[1:5])) for row in frames[frame]]
    if not seen:
        return None, []
    check = f'Someone asks about the person outlined in red: "{question}" Does this picture clearly show the answer?'
    clear = []
    for start in range(0, len(seen), 12):
        clear += vlm.yes_probability_batch([text.to_pil(view) for _, view, _ in seen[start:start + 12]], check)
    gap = min(5.0, (rows[-1][0] - rows[0][0]) / (3 * best))
    chosen = []
    for index in sorted(range(len(seen)), key=lambda i: -clear[i]):
        if all(abs(seen[index][0][0] - seen[other][0][0]) >= gap for other in chosen):
            chosen.append(index)
        if len(chosen) == best:
            break
    # Unclear pictures invite guessing; keep a few anyway, the check is not perfect.
    chosen = [i for n, i in enumerate(chosen) if n < 3 or clear[i] >= 0.5 * max(clear)]
    evidence, pictures = [], []
    for number, index in enumerate(sorted(chosen), start=1):
        row, view, whole = seen[index]
        videos.write_jpeg(run_dir / f"look_{number:02d}_close.jpg", view, 92)
        name = f"look_{number:02d}.jpg"
        width = min(960, size[0])
        videos.write_jpeg(run_dir / name, videos.resize(whole, (width, round(width * size[1] / size[0]))), 85)
        pictures.append({"image_path": run_dir / f"look_{number:02d}_close.jpg", "timestamp": row[0]})
        evidence.append({"t": round(row[0], 2), "time": text.clock(row[0]), "person": memory.people[seed]["id"],
                         "box": [round(v, 1) for v in row[1:5]], "image": name, "caption": "",
                         "shows_answer": round(float(clear[index]), 3)})
    answer = text.clean(vlm.answer_video_frames(
        pictures, f"{question} The question is about the person outlined in red. Answer directly in one to three "
                  "sentences and name objects with their colours. Say only what the pictures show, do not guess what "
                  "happens in between, and do not mention frames or the outline.", max_new_tokens=140), 900)
    top = max(clear)
    shown = [e["time"] for e in evidence if e["shows_answer"] >= max(unclear, 0.5 * top)]
    if top < unclear:
        answer = f"I looked at {len(seen)} moments and none shows it clearly. My best guess: {answer}"
    elif shown:
        answer += f"\n\nSeen most clearly at {', '.join(dict.fromkeys(shown))}."
    return answer, evidence


def _video_rows(memory, info, seed, window):
    """[time, x1, y1, x2, y2] of one person in the pixels of the video itself."""
    scale = info.width / memory.data["size"][0]
    return [[r[0], *(v * scale for v in r[1:5])] for i in pieces_of(memory, seed, window) for r in memory.people[i]["track"]
            if window[0] - 3 <= r[0] <= window[1] + 3]


def seen_actions(memory, info, seed, window, recogniser, most=400):
    """[(start, end, action, how sure)] of one person: sitting down, getting up, reading, using a phone, talking.

    Looks once a second, or less often if the person is in view for longer than ``most`` seconds.
    """
    if recogniser is None:
        return []
    moments = [m for m in actions.moments_of(_video_rows(memory, info, seed, window), info.width) if window[0] <= m[0] <= window[1]]
    if len(moments) > most:
        moments = [moments[round(k)] for k in np.linspace(0, len(moments) - 1, most)]
    if not moments:
        return []
    return actions.timeline([t for t, _ in moments], recogniser(info, moments), actions.LIMITS)


def narrate_person(memory, info, question, phrase, seed, window, vlm, run_dir, max_moments=12, recogniser=None,
                   max_actions=8):
    """A timeline of one person (one line per phase) and a short written answer."""
    size = tuple(memory.data["size"])
    group = pieces_of(memory, seed, window)
    visible = stretches([memory.people[i] for i in group], size, window)
    if not visible:
        return (f"This person is not in view between {text.clock(window[0])} and {text.clock(window[1])}.", [], [])
    share = max(2, 16 // len(visible))
    sits, looks = [], {}
    if vlm is not None:
        # Look a little beyond the window too: a change at its edge needs a before and an after.
        around = (window[0] - 15, window[1] + 15)
        sits, looks = sitting_spans(memory, info, stretches([memory.people[i] for i in pieces_of(memory, seed, around)],
                                                            size, around), vlm)
    spans, seated = [], {}
    for number, stretch in enumerate(visible):
        for start, end, sitting in posture_phases(stretch, share, sits):
            spans.append((start, end, number))
            seated[start] = sitting
    captioned = sorted(sorted(spans, key=lambda s: s[0] - s[1])[:max_moments])  # the longest phases
    moments = []
    for (start, end, number), count in zip(captioned, _looks_per_phase(captioned, max_moments)):
        edges = np.linspace(start, end, count + 1)
        moments += [(start, *_telling_moment(visible[number], a, b)) for a, b in zip(edges, edges[1:])]
    # Sitting down and getting up are told by the phases; the recogniser adds them only where the phases say nothing.
    changes = [b[0] for a, b in zip(spans, spans[1:]) if a[2] == b[2] and seated[a[0]] != seated[b[0]]]
    done = [a for a in seen_actions(memory, info, seed, window, recogniser)
            if a[2] not in ("sits down", "stands up") or all(abs(a[0] - t) > 10 for t in changes)]
    asked, likely = asked_second(question), None
    if recogniser is not None and asked is not None and window[0] <= asked <= window[1]:
        likely = actions.at_moment(recogniser, info, _video_rows(memory, info, seed, (asked - 3, asked + 3)), asked)
        if likely:  # this answers the question; what was found around that second would only repeat or contradict it
            done = [a for a in done if a[2] in actions.LASTING or abs(a[0] - asked) > 3]
            done.append((asked, asked, likely, 1.0))
    pictured = []
    for start, _, action, _ in sorted(sorted(done, key=lambda a: (a[0] != asked, a[2] in actions.LASTING, -a[3]))[:max_actions]):
        row = min((r for s in visible for r in s["track"]), key=lambda r: abs(r[0] - start))
        pictured.append((row[0], row[1:5], action))
    images = dict(videos.iter_frames(info, sorted({info.frame_at(t) for t in [*(m[1] for m in moments),
                                                                              *(p[0] for p in pictured)]}), size))
    evidence, views, width = [], [], min(960, size[0])

    def picture(name, image, box):
        videos.write_jpeg(run_dir / name, videos.resize(text.boxed(image, box), (width, round(width * size[1] / size[0]))), 85)

    for number, (start, t, box) in enumerate(moments, start=1):
        image = images.get(info.frame_at(t))
        if image is None:
            continue
        name = f"moment_{number:02d}.jpg"
        picture(name, image, box)
        views.append(text.to_pil(context_view(image, box)))
        evidence.append({"t": round(t, 2), "time": text.clock(t), "person": memory.people[seed]["id"],
                         "box": [round(v, 1) for v in box], "image": name, "span": start})
    if vlm is not None and views:
        for item, caption in zip(evidence, vlm.answer_images_batch(views, text.ACTION_PROMPT, 60, text.SYSTEM)):
            caption = text.clean_caption(caption)
            near = [v for t, v in looks.items() if abs(t - item["t"]) <= 12]
            sure = near and (np.mean(near) > 0.6 if seated[item["span"]] else np.mean(near) < 0.35)
            wrong = r"\b(stand\w*|walk\w*)\b" if seated[item["span"]] else r"\b(sit\w*|seated)\b"
            # One frame can fool the caption; the repeated posture checks are more reliable.
            item["caption"] = "" if sure and re.search(wrong, caption or "", re.I) else caption
    captions = {}
    for item in evidence:
        said = captions.setdefault(item["span"], [])
        if item.get("caption") and item["caption"] not in [c for _, _, c in said]:
            said.append((item["t"], item["time"], item["caption"]))
    for number, (t, box, action) in enumerate(pictured, start=1):
        image = images.get(info.frame_at(t))
        if image is not None:
            name = f"action_{number:02d}.jpg"
            picture(name, image, box)
            evidence.append({"t": round(t, 2), "time": text.clock(t), "person": memory.people[seed]["id"],
                             "box": [round(v, 1) for v in box], "image": name, "caption": action, "action": True})
    evidence.sort(key=lambda e: e["t"])

    facts = []
    for position, (start, end, number) in enumerate(spans):
        stretch = visible[number]
        parts = []
        if start == stretch["first_seen"]:
            parts.append(f"comes in from the {stretch['enters']}" if stretch["enters"] and start > window[0] + 1
                         else "already in view" if start <= window[0] + 1
                         else "first seen" if position == 0 else "seen again")
        before = next((spans[p] for p in range(position - 1, -1, -1) if spans[p][2] == number), None)
        if seated[start]:
            again = any(seated[s] for s, _, _ in spans[:position])
            parts.append(("sits down again" if again else "sits down") if before else "sitting")
        else:
            if before and seated[before[0]]:
                parts.append("gets up")
            moved = movement(stretch, start, end)
            values = [v for t, v in looks.items() if start <= t <= end]
            if moved == "stays in one place" and values and float(np.mean(values)) < 0.4:
                moved = "stands in one place"
            parts.append(moved)
        if end == stretch["last_seen"]:
            if seated[start] and end < window[1] - 2 and looks.get(end, 1.0) < 0.35:
                parts.append("gets up and goes")
            parts.append("still in view" if end >= window[1] - 2
                         else f"leaves at the {stretch['leaves']} edge" if stretch["leaves"] else "then lost from view")
        line = f"{text.clock(start)}-{text.clock(end)}: {'; '.join(parts)}."
        following = spans[position + 1][0] if position + 1 < len(spans) else math.inf
        told = [(t, f" At {time}: {caption}") for t, time, caption in captions.get(start, [])]
        told += [(a, f" At {text.clock(a)}: {what}." if what not in actions.LASTING or a == b else
                  f" From {text.clock(a)} to {text.clock(b)}: {what}.")
                 for a, b, what, _ in done if (start <= a or position == 0) and a < following]
        line += "".join(words for _, words in sorted(told))
        facts.append(line)
        if end == stretch["last_seen"] and number + 1 < len(visible) and visible[number + 1]["first_seen"] - end >= 15:
            facts.append(f"{text.clock(end)}-{text.clock(visible[number + 1]['first_seen'])}: "
                         "not tracked (hidden, or out of view).")
    label = memory.people[seed].get("label") or phrase
    first, last = visible[0]["first_seen"], visible[-1]["last_seen"]
    until = "the video ends" if window[1] >= memory.duration - 1 else "this part of the video ends"
    ending = (f"Still in view when {until} at {text.clock(window[1])}." if last >= window[1] - 2
              else f"Last seen at {text.clock(last)}; not seen again before {until} at {text.clock(window[1])}.")
    ending = (f"Already in view at {text.clock(first)}. " if first <= window[0] + 1
              else f"First seen at {text.clock(first)}. ") + ending
    if TIMELINE_WORDS.search(question):  # they asked for the times: give the timeline itself
        return "\n".join([f"Here is what I saw of {_the(label)}:", *(f"• {fact}" for fact in [*facts, ending])]), \
            [*facts, ending], evidence
    answer = None
    if vlm is not None:
        prompt = (f"Question about a video: {question}\n"
                  f"The person asked about ({label}) was tracked in these stretches:\n- " + "\n- ".join(facts)
                  + f"\nIn short: {ending}"
                  + "\n\nAnswer the question in two to five sentences, in time order, like someone who watched the "
                    "video. Always say when they sit down, get up, come in or leave, and the actions given with a time. Use only the timeline: do not "
                    "add places, objects or actions it does not mention. Losing sight of the person for a while does not mean they left.")
        answer = whole_sentences(text.clean(vlm.answer_text(prompt, max_new_tokens=360), 2000))
    if not answer:
        answer = f"I found {label}. " + " ".join(facts)
    if likely:
        answer = f"At {text.clock(asked)} it looks like this person {likely}.\n\n{answer}"
    # The VLM's wording can blur when the person came and left; the tracked times are exact, so state them.
    return f"{answer}\n\n{ending}", [*facts, ending], evidence


def whole_sentences(answer):
    """Without the unfinished last sentence of a text that reached the length limit."""
    if not answer or re.search(r"[.!?][\"'\u201d)]*$", answer):
        return answer
    ends = [m.end() for m in re.finditer(r"[.!?](?=\s)", answer)]
    return answer[:ends[-1]] if ends else answer


def _the(label):
    return re.sub(r"^(a|an) ", "the ", label)


def is_vague(phrase):
    """'guy', 'this person': nothing that tells one person from another."""
    return bool(PRONOUNS.fullmatch(phrase)) or (
        not colours.query_colors(phrase) and not attribute_words(phrase) and len(phrase.split()) == 1)


def people_in_view(memory, phrase, window):
    """Who a vague phrase could mean: the index of each person's clearest track, longest in view first."""
    gender = question_gender(phrase)
    found = {}
    for person in memory.people:
        inside = [r for r in person["track"] if window[0] <= r[0] <= window[1]]
        if inside:
            entry = found.setdefault(person["identity"], {"seconds": 0, "pieces": []})
            entry["seconds"] += len(inside)
            entry["pieces"].append(person)
    people = []
    for entry in found.values():
        said = [description_gender(p.get("description")) for p in entry["pieces"] for _ in range(p["observations"])]
        known = [g for g in said if g]
        if gender and known and max(set(known), key=known.count) != gender:
            continue
        people.append(entry)
    people.sort(key=lambda e: -e["seconds"])
    index_of = {p["id"]: i for i, p in enumerate(memory.people)}
    return [index_of[max(e["pieces"], key=lambda p: (p.get("label") is not None, p["duration"]))["id"]]
            for e in people]


def which_person(memory, phrase, people, run_dir, limit=12):
    """Ask back instead of guessing."""
    candidates = [_candidate(memory, index, run_dir) for index in people[:limit]]
    more = f" (the {limit} longest in view are shown)" if len(people) > limit else ""
    return {"status": "which_person", "candidates": candidates,
            "answer": f"Which person do you mean by \u201c{phrase}\u201d? I see {len(people)} possible people{more}. "
                      "Click a photo, or ask again with what they are wearing."}


def answer_person(memory, info, question, phrase, window, models, run_dir, verify=True, last_person=None):
    """``last_person``: id of the person the conversation is about, for "he", "she" and "this guy"."""
    asked = window
    if "present" in presence_kinds(question, parse_time_range(question, memory.duration))[0]:
        window = (0.0, memory.duration)  # "is the man in red there at 5:00?": look for him everywhere, he may not be
    if is_vague(phrase):
        people = people_in_view(memory, phrase, window)
        known = next((i for i, p in enumerate(memory.people) if p["id"] == last_person), None)
        if known is not None:
            others = [(0.0, i, {}) for i in people if memory.people[i]["identity"] != memory.people[known]["identity"]]
            ranked = [(1.0, known, {}), *others]
            result = _story(memory, info, question, phrase, known, ranked, {i: s for s, i, _ in ranked}, {}, asked,
                            models, run_dir)
            return {**result, "same_person": True}
        if len(people) > 1:
            return which_person(memory, phrase, people, run_dir)
        if people:
            ranked = [(1.0, people[0], {})]
            return _story(memory, info, question, phrase, people[0], ranked, {people[0]: 1.0}, {}, asked, models,
                          run_dir)
    clip = models.get("clip")
    ranked = score_people(memory, phrase, window, clip)
    if not ranked:
        return {"status": "not_found", "answer": f"Nobody is visible between {text.clock(window[0])} and "
                                                 f"{text.clock(window[1])}.", "candidates": []}
    scores = {index: score for score, index, _ in ranked}
    verified = {}
    if verify:
        verified = verify_people(memory, info, phrase, ranked, models.get("segmenter"), models.get("vlm"))
        fit = {index: parts.get("looks") for _, index, parts in ranked}
        scores = {index: combined_score(score, verified.get(index), fit[index]) for index, score in scores.items()}
    seed = max(scores, key=scores.get)
    check = verified.get(seed) or {}
    if verified and (check.get("sam") or 0.0) < 0.15 and (check.get("vlm") or 0.0) < 0.3:
        candidates = _candidates(memory, ranked, scores, verified, run_dir)
        return {"status": "not_found", "candidates": candidates,
                "answer": (f"I could not find a {phrase} between {text.clock(window[0])} and "
                           f"{text.clock(window[1])}. Try describing their clothing differently.")}
    result = _story(memory, info, question, phrase, seed, ranked, scores, verified, asked, models, run_dir)
    found = next(parts.get("details") for _, index, parts in ranked if index == seed) or {}
    missing = [name for name, value in found.items() if value < 0.2]
    if missing:
        result["missing"] = missing
        result["answer"] = (f"I see nobody who fits all of that between {text.clock(window[0])} and "
                            f"{text.clock(window[1])}. This is the closest match, but I do not see "
                            f"{' or '.join(missing)}.\n\n{result['answer']}")
    return result


def presence_kinds(question, found=None):
    """What the question asks about being in view, see presence.time_question; ``found`` is its time range."""
    rest = question.replace(found[2], " ") if found else question
    phrase = person_phrase(rest)
    if phrase:
        words = r"\W+".join(map(re.escape, re.findall(r"[a-z-]+", phrase)))
        rest = re.sub(rf"\b{words}\b", " ", rest, count=1, flags=re.I)
    return presence.time_question(rest, PERSON_WORDS), bool(presence.YES_NO.match(rest.lower()))


def tell_presence(memory, info, question, kinds, yes_no, seed, found, window, run_dir, limit=8):
    """When this person is in view, comes, leaves or returns: read from the tracked times, without a language model."""
    size = tuple(memory.data["size"])
    visible = stretches([memory.people[i] for i in pieces_of(memory, seed)], size)  # the whole video: what came before?
    moment = re.match(rf"(?:at|around|near|about) {MOMENT}$", found[2].strip().lower()) if found else None
    at = min(_moment(_span(moment, 0)), memory.duration) if moment and "present" in kinds else None
    answer, facts, times = presence.answer(kinds, visible, memory.duration, window, yes_no, at, size[0])
    if len(times) > limit:
        times = [times[i] for i in np.linspace(0, len(times) - 1, limit).round().astype(int)]
    rows = {row[0]: row for stretch in visible for row in stretch["track"]}
    images = dict(videos.iter_frames(info, sorted({info.frame_at(t) for t in times}), size))
    evidence = []
    for number, t in enumerate(times, start=1):
        image, box = images.get(info.frame_at(t)), rows[t][1:5]
        if image is not None:
            name, width = f"moment_{number:02d}.jpg", min(960, size[0])
            videos.write_jpeg(run_dir / name, videos.resize(text.boxed(image, box),
                                                            (width, round(width * size[1] / size[0]))), 85)
            evidence.append({"t": round(t, 2), "time": text.clock(t), "person": memory.people[seed]["id"],
                             "box": [round(v, 1) for v in box], "image": name, "caption": ""})
    return answer, facts, evidence


def _story(memory, info, question, phrase, seed, ranked, scores, verified, window, models, run_dir):
    answer, facts, evidence = None, [], []
    found = parse_time_range(question, memory.duration)
    kinds, yes_no = presence_kinds(question, found)
    if kinds:
        answer, facts, evidence = tell_presence(memory, info, question, kinds, yes_no, seed, found, window, run_dir)
    elif needs_a_look(question, phrase):
        answer, evidence = look_for_answer(memory, info, question, seed, window, models.get("vlm"), run_dir)
    if not answer or (not kinds and TELL_ALL.search(question)):
        story, facts, moments = narrate_person(memory, info, question, phrase, seed, window, models.get("vlm"), run_dir,
                                               recogniser=models.get("actions"))
        answer = f"{answer}\n\n{story}" if answer else story
        evidence = sorted([*evidence, *moments], key=lambda e: e["t"])
    crop = _copy_crop(memory, seed, run_dir)
    return {"status": "answered", "answer": answer, "facts": facts, "evidence": evidence,
            "person": {"id": memory.people[seed]["id"], "identity": memory.people[seed]["identity"],
                       "label": memory.people[seed].get("label"),
                       "description": memory.people[seed].get("description"),
                       "tracks": [memory.people[i]["id"] for i in pieces_of(memory, seed, window)], "crop": crop},
            "candidates": _candidates(memory, ranked, scores, verified, run_dir)}


def _copy_crop(memory, index, run_dir):
    name = memory.people[index]["views"][0]["crop"]
    source = Path(memory.folder) / "people" / name
    if source.is_file():
        shutil.copyfile(source, Path(run_dir) / name)
    return name


def _candidate(memory, index, run_dir):
    """One person to choose from. Times cover all their tracks, not only the pictured one."""
    person = memory.people[index]
    pieces = [memory.people[i] for i in pieces_of(memory, index)]
    return {"id": person["id"], "identity": person["identity"],
            "first_seen": min(p["first_seen"] for p in pieces), "last_seen": max(p["last_seen"] for p in pieces),
            "label": person.get("label"), "crop": _copy_crop(memory, index, run_dir)}


def _candidates(memory, ranked, scores, verified, run_dir, limit=8):
    return [{**_candidate(memory, index, run_dir), "score": round(scores.get(index, score), 3),
             "match": {k: v for k, v in parts.items() if k not in ("tracks", "details")},
             "verified": verified.get(index)}
            for score, index, parts in sorted(ranked, key=lambda r: -scores.get(r[1], r[0]))[:limit]]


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
    identity = memory.people[index]["identity"]
    ranked = [(1.0, index, {})] + [r for r in ranked if memory.people[r[1]]["identity"] != identity]
    scores = {i: s for s, i, _ in ranked}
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
    from src.video_memory.build import notable_people

    vlm = models.get("vlm")
    whole = (end - start) >= 0.95 * memory.duration
    if SUMMARY_WORDS.search(question) and options is None:
        if whole:
            notes = [f"Overall: {memory.data.get('summary') or ''}"] + [
                f"[{text.clock(m['start'])}-{text.clock(m['end'])}] {m['summary']}" for m in minutes]
        elif end - start <= 360:
            notes = text.window_notes(scenes, notable_people(memory.people, tuple(memory.data["size"])), start, end,
                                      limit=60)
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

def ask(memory, question, models, run_root=None, object_runner=None, last_person=None):
    """Answer ``question`` from ``memory`` (a Memory or a memory folder).

    ``last_person`` is the id of the person talked about before, so that "he" and "she" can refer to them.
    """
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
        result = answer_person(memory, info, question, phrase, window, models, run_dir, last_person=last_person)
    else:
        result = answer_scene(memory, question, window, models, run_dir)
    result = {**base, **result}
    (run_dir / "answer.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    return result
