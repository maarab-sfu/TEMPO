"""Stage 4: pick the object the question is about and write a cited answer."""
from __future__ import annotations

import math
import re

from src.object_history.geometry import format_time

TOOK = re.compile(
    r"\b(?:took|take[sn]?|taking|stole|steal(?:s|ing)?|stolen|grab(?:s|bed|bing)?|"
    r"pick(?:s|ed|ing)?\s+(?:it\s+|them\s+)?up|remov(?:e|es|ed|ing)|walk(?:s|ed)?\s+off|"
    r"carr(?:y|ies|ied)\s+(?:it\s+)?(?:off|away|out)|who\s+has|ended\s+up|thief|theft)\b",
    re.IGNORECASE,
)
LEFT = re.compile(
    r"\b(?:left|leave[s]?|leaving|abandon(?:s|ed|ing)?|brought|bring[s]?|put|puts|placed?|plac(?:es|ing)|"
    r"set(?:s)?\s+(?:it\s+)?down|drop(?:s|ped)?|owner|whose|belong(?:s|ed)?|forgot|forgotten)\b",
    re.IGNORECASE,
)
WHERE = re.compile(r"\bwhere\b", re.IGNORECASE)
WHEN = re.compile(r"\b(?:when|what\s+time|how\s+long)\b", re.IGNORECASE)
CLOCK = re.compile(r"\b(?:(\d{1,2}):)?(\d{1,2}):(\d{2}(?:\.\d+)?)\b")
MINUTES = re.compile(r"\b(?:minute\s+(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*(?:min|mins|minutes)\b)", re.IGNORECASE)
SECONDS = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds)\b", re.IGNORECASE)


def question_intent(question):
    question = question or ""
    took, left = bool(TOOK.search(question)), bool(LEFT.search(question))
    # "Who took the laptop he left?" is about the taking; "left" describes the object.
    primary = "took" if took else "left" if left else "story"
    return {"primary": primary, "took": took, "left": left,
            "where": bool(WHERE.search(question)), "when": bool(WHEN.search(question))}


def question_time(question):
    """A time mentioned in the question, in seconds, or None."""
    question = question or ""
    match = CLOCK.search(question)
    if match:
        hours = float(match.group(1) or 0)
        return hours * 3600 + float(match.group(2)) * 60 + float(match.group(3))
    match = MINUTES.search(question)
    if match:
        return float(match.group(1) or match.group(2)) * 60
    match = SECONDS.search(question)
    if match:
        return float(match.group(1))
    return None


def stay_summary(scan, stay):
    samples = scan.samples
    first, last = samples[stay.first].t, samples[stay.last].t
    states = list(stay.states.values())
    visible = sum(s in ("seen", "present") for s in states)
    occluded = sum(s == "occluded" for s in states)
    attended = list(stay.attended.values())
    return {
        "id": stay.id,
        "box": [round(v, 1) for v in stay.anchor],
        "first_seen": round(first, 2),
        "last_seen": round(last, 2),
        "duration": round(last - first, 2),
        "arrival": None if stay.before is None else [round(samples[stay.before].t, 2), round(first, 2)],
        "departure": None if stay.after is None else [round(last, 2), round(samples[stay.after].t, 2)],
        "detections": len(stay.hits),
        "peak_score": round(stay.peak_score, 3),
        "mean_score": round(stay.mean_score, 3),
        "hidden_fraction": round(occluded / max(1, len(states)), 3),
        "visible_fraction": round(visible / max(1, len(states)), 3),
        "attended_fraction": round(sum(attended) / max(1, len(attended)), 3),
    }


def unattended_periods(scan, stay, min_seconds=10.0):
    """Periods while the object rests with nobody next to it."""
    periods, start, previous = [], None, None
    for position in range(stay.first, stay.last + 1):
        near = stay.attended.get(position, True)
        t = scan.samples[position].t
        if not near and start is None:
            start = t
        if near and start is not None:
            if previous - start >= min_seconds:
                periods.append([round(start, 2), round(previous, 2)])
            start = None
        previous = t
    if start is not None and previous - start >= min_seconds:
        periods.append([round(start, 2), round(previous, 2)])
    return periods


def rank_stays(scan, stays, intent, at_time=None):
    """Order candidate stays by how well they fit the question (before dense analysis)."""
    return sorted(stays, key=lambda stay: stay_score(scan, stay, intent, at_time), reverse=True)


def stay_score(scan, stay, intent, at_time=None):
    """How well one stay fits the question, from the sparse scan alone."""
    duration = scan.samples[-1].t if scan.samples else 0.0

    def score(stay):
        summary = stay_summary(scan, stay)
        value = (0.5 * math.log1p(summary["duration"]) + 2.0 * summary["peak_score"]
                 + 0.5 * math.log1p(summary["detections"]))
        moved_in, moved_out = stay.before is not None, stay.after is not None
        if intent["primary"] == "took":
            value += 4.0 if moved_out else -6.0
            value += 1.0 if moved_in else 0.0
        elif intent["primary"] == "left":
            value += 4.0 if moved_in else -2.0
            value += 2.0 * (1 - summary["attended_fraction"])
        else:
            value += 1.5 * moved_in + 1.5 * moved_out
        if at_time is not None:
            # A time in the question points at the event asked about: the removal for "who
            # took", the placement for "who left", otherwise anywhere in the stay.
            span = {"took": summary["departure"], "left": summary["arrival"]}.get(intent["primary"])
            if span:
                # A long interval means the change happened out of sight at an unknown moment.
                certainty = 30.0 / (30.0 + max(0.0, span[1] - span[0] - 15.0))
            else:
                span, certainty = [summary["first_seen"], summary["last_seen"]], 1.0
            gap = max(span[0] - at_time, at_time - span[1], 0.0)
            value += 12.0 * certainty * math.exp(-gap / 60.0)
        value += 1.0 * summary["visible_fraction"]
        # Objects that sit in view the whole time are scenery unless asked about.
        if stay.before is None and stay.after is None and summary["duration"] > 0.8 * duration:
            value -= 2.0
        return value

    return score(stay)


def instance_fit(instance, intent):
    """Small adjustment after the dense analysis: did it find what the question asks about?"""
    removal, placement = instance.get("removal") or {}, instance.get("placement") or {}
    if intent["primary"] == "took":
        value = 1.5 * bool(removal.get("person")) + 0.5 * bool(removal.get("carried"))
        if (instance.get("identity") or {}).get("verdict") == "likely_different":
            value += 0.5
        return value
    if intent["primary"] == "left":
        return 1.5 * bool(placement.get("person"))
    return 0.75 * bool(placement.get("person")) + 0.75 * bool(removal.get("person"))


def identity_verdict(similarity, same=0.82, different=0.62):
    if similarity is None:
        return "unknown"
    if similarity >= same:
        return "likely_same"
    if similarity <= different:
        return "likely_different"
    return "uncertain"


def _span(interval):
    a, b = interval
    return f"{format_time(a)}" if abs(b - a) < 0.6 else f"{format_time(a)}–{format_time(b)}"


def _who(person):
    if not person:
        return "someone (the person could not be identified)"
    text = person["label"]
    if person.get("description"):
        text += f" ({person['description']})"
    return text


def _exit_phrase(follow):
    if not follow:
        return ""
    ending = follow.get("ending", "")
    t = format_time(follow.get("last_seen_t", 0))
    if ending.startswith("left_view_"):
        return f"and leaves the camera view on the {ending.rsplit('_', 1)[1]} side at about {t}"
    if ending == "lost_in_view":
        return f"and is lost from view at about {t}"
    if ending == "stays_in_view":
        return f"and stays nearby (still in view at {t})"
    return f"and is still in view at {t}, when following stopped"


def compose_answer(instance, intent, object_phrase, others=()):
    """Natural-language answer built only from the measured timeline."""
    name = object_phrase.strip() or "object"
    lines = []
    summary = instance["summary"]
    place = instance.get("place_text") or "its resting place"
    arrival, departure = instance.get("placement"), instance.get("removal")
    head = f"The {name} I followed (object #{instance['id']}, {place})"
    if summary["arrival"] is None:
        lines.append(f"{head} is already there when the video starts.")
    else:
        when = _span(summary["arrival"])
        if arrival and arrival.get("person"):
            lines.append(f"{head} is put down at {when} by {_who(arrival['person'])}.")
        elif arrival and arrival.get("status") == "change_not_observed":
            lines.append(f"{head} appears at {format_time(summary['arrival'][1])}; people hid its place before "
                         "that, so I could not see who put it there.")
        else:
            lines.append(f"{head} first appears at {when}; I could not tell who put it there.")
    follow_after = (arrival or {}).get("follow_after") or {}
    if arrival and arrival.get("person") and follow_after.get("ending", "").startswith("left_view"):
        lines.append(f"{arrival['person']['label']} then walks away {_exit_phrase(follow_after)}.")
    lonely = instance.get("unattended") or []
    if lonely:
        longest = max(lonely, key=lambda p: p[1] - p[0])
        lines.append(f"It is left with nobody next to it for {format_time(longest[1] - longest[0])} "
                     f"(from {format_time(longest[0])} to {format_time(longest[1])}).")
    if summary["departure"] is None:
        lines.append(f"It is still in the same place at the end of the video ({format_time(summary['last_seen'])}).")
    else:
        when = _span(summary["departure"])
        if departure and departure.get("person"):
            verb = "picks it up and carries it away" if departure.get("carried") else "takes it"
            lines.append(f"Between {when}, {_who(departure['person'])} {verb} {_exit_phrase(departure.get('follow'))}.")
        elif departure and departure.get("status") == "change_not_observed":
            lines.append(f"It was last seen at {format_time(summary['departure'][0])}; people hid its place after "
                         f"that and by {format_time(summary['departure'][1])} it was gone, so I could not see "
                         "who took it.")
        else:
            lines.append(f"It disappears from its place between {when}; I could not see who took it.")
    verdict = instance.get("identity")
    if verdict and arrival and departure and arrival.get("person") and departure.get("person"):
        a, b = arrival["person"]["label"], departure["person"]["label"]
        text = {
            "likely_same": f"{b} looks like the same person as {a} (similar clothing colours).",
            "likely_different": f"{b} looks like a different person from {a} (clothing colours differ).",
            "uncertain": f"I cannot tell reliably whether {b} is the same person as {a}.",
        }.get(verdict["verdict"])
        if text:
            lines.append(text)
    if others:
        listed = ", ".join(
            f"#{o['id']} ({format_time(o['first_seen'])}–{format_time(o['last_seen'])})" for o in others[:5]
        )
        lines.append(f"Other resting {name} candidates in the video: {listed}.")
    if intent["primary"] == "took" and summary["departure"] is None:
        lines.insert(0, f"I did not see this {name} being taken.")
    return " ".join(lines)
