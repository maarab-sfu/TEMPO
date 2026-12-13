"""Answers about when somebody is in view: coming, leaving, returning, how often and how long.

They are read from the tracked times by a program, because a small language model garbles times (docs/report.md, 5.2).
"""
from __future__ import annotations

import math
import re

from src.video_memory import describe as text

WORDS = set("""
    a about again all already altogether an and any anymore appear appeared appearing appears arrive arrived arrives area
    at away back be been before building by camera came can come comes coming could did disappear disappeared disappears
    do does during each end ends enter entered entering enters ever exactly exit exited exits first for frame from get
    gets go goes gone got had has have he her here him his how i in into is it last leave leaves leaving left long
    many me minutes moment much never now of off often on once or out over per person picture place please present
    reappear reappeared reappears return returned returning returns room scene scenes second seconds see seen she show
    shown shows sight stay stayed stays still tell that the their them then there these they this those through
    time times to total until up video view visible was we went were what when will with you
""".split())
YES_NO = re.compile(r"\s*(?:and |but |so )?(is|was|are|were|does|did|do|has|have|can)\b")
BACK = r"(?:com\w+|came|g[eo]t\w*|go(?:es)?|went|is|are|was|were|be) back|(?:return|reappear)\w*|(?:appear\w*|seen|visible|see \w+) again"
LEAVE = r"leav\w+|left|exit\w*|disappear\w*|(?:go(?:es)?|went|gets?|got) (?:out|away|off)"
COME = r"(?:appear|arriv|enter)\w*|(?:come|comes|came|coming|show|shows|get|gets|got)(?: up| in| into| here| there)?\b(?! back)"
THERE = r"there|here|visible|present|seen|see|stay\w*|still|in (?:the )?(?:view|sight|video|picture|frame|scene|room|building|area|place)"
EDGE = {"left": "the left edge", "right": "the right edge", "top": "the top edge", "bottom": "the bottom edge"}


def time_question(question, people=()):
    """What a question about presence asks for: a list such as ['leave', 'back'], or [] for other questions.

    ``question`` comes without the description of the person and without its time range. Any word that has nothing to
    do with being in view ("sit down", "the bag") means that this is another kind of question.
    """
    rest = question.lower().replace("’", "'")
    words = re.findall(r"[a-z]+", rest)
    if any(w not in WORDS and w not in people for w in words) or re.search(r"\bwhat\b(?! times?\b)", rest):
        return []
    back = re.search(rf"\b(?:{BACK})\b", rest)
    others = re.sub(rf"\b(?:{BACK})\b", " ", rest)
    leave = re.search(rf"\b(?:{LEAVE})\b", others)
    if re.search(r"\bhow (?:many times|often)\b", rest):
        return ["count_back" if back else "count_leave" if leave else "count"]
    if re.search(r"\bhow (?:long|much time|many (?:minutes|seconds))\b", rest):
        return ["away" if back or re.search(r"\b(?:gone|away|out)\b", rest) else "long"]
    if re.search(r"\blast (?:seen|see|appear\w*|visible|time|in view)\b|\bsee \w+ last\b", rest):
        return ["last"]
    asks_when = re.search(r"\b(?:when|what times?)\b", rest)
    if not asks_when and not YES_NO.match(rest):
        return []
    kinds = []
    if re.search(rf"\b(?:{COME})\b", re.sub(rf"\b(?:{LEAVE})\b", " ", others)) or (
            asks_when and re.search(r"\bfirst (?:seen|see|visible|in view|there)\b|\bsee \w+ first\b", others)):
        kinds.append("come")
    if leave:
        kinds.append("leave")
    if back:
        kinds.append("back")
    if not kinds and re.search(rf"\b(?:{THERE})\b", rest):
        kinds.append("all" if asks_when else "present")
    return kinds


def visits(stretches, width=None, hidden=30.0, passing=12.0):
    """Stretches of being in view joined into visits.

    Somebody who vanishes away from the edge and is soon back in the same place was covered by somebody or missed by
    the detector, and did not leave: within ``passing`` seconds, or within ``hidden`` seconds if they were standing or
    sitting still. Somebody who walked may have gone through a door and come back.
    """
    out = []
    for s in stretches:
        if width:  # people are looked for once per second: a walker is rarely caught right at the edge
            s = {**s, "enters": s["enters"] or _heading(s["track"][1::-1], width),
                 "leaves": s["leaves"] or _heading(s["track"][-2:], width)}
        first, last = s["track"][0][1:5], s["track"][-1][1:5]
        gap = s["first_seen"] - out[-1]["end"] if out else math.inf
        if gap <= hidden and not out[-1]["leaves"] and not s["enters"] \
                and _same_place(out[-1]["last_box"], first) and (
                    gap <= passing or out[-1]["rests"] and _rests(s["track"][::-1])):
            out[-1]["hidden"].append((out[-1]["end"], s["first_seen"]))
            out[-1].update(end=s["last_seen"], leaves=s["leaves"], last_box=last, rests=_rests(s["track"]))
        else:
            out.append({"start": s["first_seen"], "end": s["last_seen"], "enters": s["enters"], "leaves": s["leaves"],
                        "first_box": first, "last_box": last, "rests": _rests(s["track"]), "hidden": []})
    return out


def _heading(steps, width):
    """The side that somebody reaches with one more step like the one from ``steps[0]`` to ``steps[1]``, or None."""
    if len(steps) < 2 or abs(steps[1][0] - steps[0][0]) > 2:
        return None
    (_, x0, _, x1, _), (_, a0, b0, a1, b1) = steps[0][:5], steps[1][:5]
    move = ((a0 + a1) - (x0 + x1)) / 2
    if abs(move) < 0.2 * (b1 - b0):
        return None
    return "left" if a0 + move <= 0 else "right" if a1 + move >= width else None


def _same_place(a, b, reach=0.5):
    """The boxes' upper ends are near each other, measured in heights: the legs are often covered."""
    height = max(a[3] - a[1], b[3] - b[1], 1.0)
    return math.dist(((a[0] + a[2]) / 2, a[1]), ((b[0] + b[2]) / 2, b[1])) <= reach * height


def _rests(track, seconds=4.0):
    """Was the person standing or sitting still at the end of this track (its start, if given in reverse)?"""
    end = track[-1]
    return all(_same_place(row[1:5], end[1:5], 0.25) for row in track if abs(row[0] - end[0]) <= seconds)


def _times(n):
    return {1: "once", 2: "twice"}.get(n, f"{n} times")


def _length(seconds):
    seconds = int(round(seconds))
    minutes, rest = divmod(seconds, 60)
    parts = [f"{n} {unit}{'s' * (n != 1)}" for n, unit in ((minutes, "minute"), (rest, "second")) if n]
    return " and ".join(parts) or "a moment"


class _Teller:
    def __init__(self, found, duration, window):
        self.visits, self.duration, self.window = found, duration, window
        self.whole = window[0] <= 1 and window[1] >= duration - 1
        self.clock = text.clock
        low, high = window[0] - 0.5, window[1] + 0.5
        self.comes = [i for i, v in enumerate(found) if not self.from_start(v) and low <= v["start"] <= high]
        self.leaves = [i for i, v in enumerate(found) if not self.to_end(v) and low <= v["end"] <= high]
        self.backs = [i for i in self.comes if i]
        self.inside = [i for i, v in enumerate(found) if v["start"] <= high and v["end"] >= low]
        self.span = "" if self.whole else f" between {self.clock(window[0])} and {self.clock(window[1])}"

    def from_start(self, v):
        return v["start"] <= 1

    def to_end(self, v):
        return v["end"] >= self.duration - 2

    def arrival(self, i):
        v = self.visits[i]
        if self.from_start(v):
            return "were already in view when the video starts"
        if v["enters"]:
            return f"came {'back ' if i else ''}in from {EDGE[v['enters']]} of the picture at {self.clock(v['start'])}"
        return f"were {'seen again' if i else 'first seen'} at {self.clock(v['start'])}"

    def departure(self, i):
        v = self.visits[i]
        if self.to_end(v):
            return "They were still in view when the video ends"
        if v["leaves"]:
            return f"They left at {EDGE[v['leaves']]} of the picture at {self.clock(v['end'])}"
        return f"I lost sight of them at {self.clock(v['end'])}"

    def after(self, i):
        """What happens after the end of visit ``i``."""
        if self.to_end(self.visits[i]):
            return ""
        return (f" and they {self.arrival(i + 1)}" if i + 1 < len(self.visits) else " and did not see them again"
                if not self.visits[i]["leaves"] else " and were not seen again")

    # each answer: (sentence, [(visit, 'start' or 'end') to show])

    def come(self):
        if self.comes:
            i = self.comes[0]
            more = len(self.comes) - 1
            lead = f"They {self.arrival(i)}."
            if self.whole and self.from_start(self.visits[0]):
                lead = f"They were already in view when the video starts. Later they {self.arrival(i)}."
            return lead + (f" They came back into view {_times(more)} after that." if more else ""), \
                [(i, "start") for i in self.comes]
        if self.inside and self.from_start(self.visits[self.inside[0]]) and self.whole:
            return "They were already in view when the video starts.", [(0, "start")]
        return f"I did not see them come into view{self.span}.", []

    def leave(self):
        if not self.leaves:
            return f"They did not go out of view{self.span}" + (
                ": they were still there when the video ends." if self.whole else "."), [(self.inside[-1], "end")]
        shown = [(i, "end") for i in self.leaves]
        first, last = self.leaves[0], self.leaves[-1]
        if len(self.leaves) == 1:
            return self.departure(first) + self.after(first) + ".", shown
        return (f"They went out of view {_times(len(self.leaves))}{self.span}. The first time: "
                f"{self.departure(first)}{self.after(first)}. The last time: {self.departure(last)}{self.after(last)}."), shown

    def back(self):
        if not self.backs:
            if not self.leaves:
                return f"They did not go out of view{self.span}, so there was nothing to come back from.", []
            last = self.leaves[-1]
            return (f"I did not see them come back{self.span}. "
                    f"{self.departure(last)}."), [(last, "end")]
        i = self.backs[0]
        sentence = f"{self.departure(i - 1)} and they {self.arrival(i)}."
        if len(self.backs) > 1:
            sentence += f" In all they came back {_times(len(self.backs))}{self.span}."
        return sentence, [(i, "start") for i in self.backs]

    def count(self):
        n = len(self.inside)
        return (f"They were in view {_times(n)}{self.span}." if n > 1 else
                f"They were in view once{self.span}, without leaving in between."), [(i, "start") for i in self.inside]

    def count_leave(self):
        return f"They went out of view {_times(len(self.leaves))}{self.span}." if self.leaves else self.leave()[0], \
            [(i, "end") for i in self.leaves]

    def count_back(self):
        return f"They came back {_times(len(self.backs))}{self.span}." if self.backs else self.back()[0], \
            [(i, "start") for i in self.backs]

    def long(self):
        low, high = self.window
        total = sum(min(self.visits[i]["end"], high) - max(self.visits[i]["start"], low) for i in self.inside)
        n = len(self.inside)
        return f"They were in view for about {_length(total)}{self.span}" + (
            f", in {n} separate stretches." if n > 1 else "."), [(i, "start") for i in self.inside]

    def away(self):
        if not self.backs:
            return self.back()
        gaps = [(self.visits[i]["start"] - self.visits[i - 1]["end"], i) for i in self.backs]
        sentence = (f"They were out of view for about {_length(gaps[0][0])}: "
                    f"{self.departure(gaps[0][1] - 1)} and they {self.arrival(gaps[0][1])}.")
        if len(gaps) > 1:
            longest = max(gaps)
            sentence += (f" That was the first of {len(gaps)} times; the longest lasted about {_length(longest[0])}, "
                         f"until {self.clock(self.visits[longest[1]]['start'])}.")
        return sentence, [(i, "start") for _, i in gaps]

    def last(self):
        i = self.inside[-1]
        if self.visits[i]["end"] > self.window[1] + 0.5:
            return f"They were still in view at {self.clock(self.window[1])}.", [(i, "start")]
        return self.departure(i) + self.after(i) + ".", [(i, "end")]

    def all(self):
        return self.count()

    def present(self, at=None):
        if at is None:
            return f"Yes. {self.count()[0]}", [(i, "start") for i in self.inside]
        now = next((i for i, v in enumerate(self.visits) if v["start"] - 1 <= at <= v["end"] + 1), None)
        if now is not None:
            covered = any(a + 1 < at < b - 1 for a, b in self.visits[now]["hidden"])
            return (f"Probably: at {self.clock(at)} I could not see them, but they were in the same place just before "
                    "and after." if covered else f"Yes, they were in view at {self.clock(at)}."), [(now, at)]
        before = [i for i, v in enumerate(self.visits) if v["end"] < at]
        after = [i for i, v in enumerate(self.visits) if v["start"] > at]
        sentence = f"No, I did not see them at {self.clock(at)}."
        if before:
            sentence += f" {self.departure(before[-1])}."
        if after:
            sentence += f" They {self.arrival(after[0])}."
        return sentence, [(i, "end") for i in before[-1:]] + [(i, "start") for i in after[:1]]


def answer(kinds, stretches, duration, window, yes_no=False, at=None, width=None):
    """(answer, facts, moments): a direct sentence, one line per visit, and the (time, box) pairs worth showing."""
    found = visits(stretches, width)
    tell = _Teller(found, duration, window)
    if not tell.inside and at is None:
        return f"I did not see them{tell.span}.", [], []
    sentences, shown = [], []
    for kind in kinds:
        said, places = tell.present(at) if kind == "present" else getattr(tell, kind)()
        happened = {"back": tell.backs, "leave": tell.leaves, "come": tell.comes}.get(kind)
        if yes_no and happened is not None and len(kinds) == 1:
            sure = kind != "leave" or any(found[i]["leaves"] for i in happened)
            said = ("No. " if not happened else "Yes. " if sure else "Probably. ") + said
        sentences.append(said)
        shown += places
    facts = []
    for i in tell.inside:
        v = found[i]
        line = f"They {tell.arrival(i)}. {tell.departure(i)}."
        if v["hidden"]:
            n, longest = len(v["hidden"]), max(b - a for a, b in v["hidden"])
            line += (f" In between {'was one gap' if n == 1 else f'were {n} gaps'} of at most {_length(longest)}, but they "
                     "were in the same place afterwards, so I do not count that as leaving.")
        facts.append(f"{text.clock(v['start'])}-{text.clock(v['end'])}: {line}")
    moments = []
    for i, place in shown:
        v = found[i]
        t = v[place] if isinstance(place, str) else min(
            (row[0] for s in stretches for row in s["track"]), key=lambda t: abs(t - place))
        if t not in moments and (at is not None or window[0] - 0.5 <= t <= window[1] + 0.5):
            moments.append(t)
    return " ".join(sentences), facts, sorted(moments)
