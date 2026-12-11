"""Prompts and image helpers for describing people and scenes with the local VLM."""
from __future__ import annotations

import re

import cv2
import numpy as np
from PIL import Image

PERSON_PROMPT = (
    "Describe this person in one sentence: gender, age group, hair, top (colour and type), bottoms (colour and "
    "type), and anything they carry. Describe only what is visible."
)
SCENE_PROMPT = (
    "Describe this video frame in one or two sentences: the place, how many people are visible, what they are "
    "doing, and notable objects or text. Describe only what is visible."
)
ACTION_PROMPT = (
    "One person is outlined in red. In one short sentence, say what that person is doing (for example standing, "
    "walking, sitting, talking to someone, using a phone, carrying something) and where they are. Describe only "
    "that person, and do not mention the red outline."
)
SYSTEM = "You describe video frames. Always respond in English. Describe only what is visible. Be concise."


def clean(text, limit=400):
    text = re.sub(r"\s+", " ", (text or "")).strip().strip('"')
    return text[:limit]


def clean_caption(text):
    """Drop references to the drawn outline ('the person in the red box is ...' -> 'The person is ...')."""
    text = clean(text)
    text = re.sub(r"\s*,?\s*\b(?:who is |that is )?(?:inside|in|within|outlined (?:in|by)|marked (?:by|with)|"
                  r"highlighted (?:in|by)) (?:the |a )?red (?:box|outline|rectangle|frame|square)\b,?", "", text,
                  flags=re.I)
    text = re.sub(r"\s*,?\s*\bwith (?:a|the) red (?:box|outline|rectangle|frame|square) (?:drawn )?around "
                  r"(?:them|him|her|it)\b", "", text, flags=re.I)
    text = re.sub(r"\boutlined in red\b,?\s*", "", text, flags=re.I)
    return text[:1].upper() + text[1:] if text else text


def to_pil(image):
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def person_crop(image, box, pad=0.12, min_side=48):
    """The person with a little margin; tiny crops are enlarged so the VLM sees detail."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = int(max(0, x1 - px)), int(max(0, y1 - py))
    x2, y2 = int(min(width, x2 + px)), int(min(height, y2 + py))
    crop = image[y1:max(y2, y1 + 2), x1:max(x2, x1 + 2)]
    side = min(crop.shape[:2])
    if side < min_side:
        factor = min_side / max(side, 1)
        crop = cv2.resize(crop, (int(crop.shape[1] * factor), int(crop.shape[0] * factor)),
                          interpolation=cv2.INTER_CUBIC)
    return crop


def boxed(image, box, color=(0, 0, 255)):
    """A copy of the frame with the box drawn, for 'the person in the red box' prompts."""
    out = image.copy()
    thickness = max(2, round(max(image.shape[:2]) / 320))
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
    return out


def clock(seconds):
    seconds = int(round(max(0.0, seconds)))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def window_notes(scenes, people, start, end, limit=None):
    """Timestamped notes (captions and people coming, going, stopping) inside [start, end)."""
    notes = [(s["t"], f"[{clock(s['t'])}] {s['caption']}") for s in scenes if start <= s["t"] < end]
    for person in people:
        label = person.get("label") or f"person {person['id']}"
        if start <= person["first_seen"] < end:
            side = f" from the {person['enters']}" if person.get("enters") else ""
            notes.append((person["first_seen"], f"[{clock(person['first_seen'])}] {label} appears{side}."))
        for stop in person.get("stops", []):
            if start <= stop["start"] < end:
                notes.append((stop["start"], f"[{clock(stop['start'])}] {label} stays in one place for "
                                             f"{stop['end'] - stop['start']:.0f}s."))
        if start <= person["last_seen"] < end and person["duration"] >= 3:
            side = f" at the {person['leaves']} edge" if person.get("leaves") else ""
            notes.append((person["last_seen"], f"[{clock(person['last_seen'])}] {label} is last seen{side}."))
    notes.sort(key=lambda n: n[0])
    lines = [text for _, text in notes]
    return lines[:limit] if limit else lines


PROMPT_VERSION = 2  # bump when the summary prompts change, so cached summaries are rewritten


def minute_prompt(start, end, lines):
    return (f"These are notes about one continuous video between {clock(start)} and {clock(end)} "
            "(descriptions of single frames, and people tracked over time):\n" + "\n".join(lines)
            + "\n\nIn two or three sentences, summarise what happens in this part of the video: who does what, "
              "and what changes. Use only the notes. If the frames show the same kind of place, it is the same "
              "place; do not invent changes of location. Mention times when useful.")


def video_prompt(minutes):
    lines = [f"[{clock(m['start'])}-{clock(m['end'])}] {m['summary']}" for m in minutes]
    return ("These are summaries of consecutive parts of one video:\n" + "\n".join(lines)
            + "\n\nWrite a short paragraph (at most six sentences) describing the whole video: the place (only "
              "say it changes if the summaries clearly describe different places), the main people and what "
              "they do, and what changes over time. Use only these summaries; do not repeat exact durations.")


def short_label(description):
    """'a woman with blonde hair in a dark blue jacket and olive pants' from a VLM sentence."""
    text = clean(description, 300)
    text = re.sub(r"^(the )?(person|individual|image|picture) (appears to be|is|shows)\s+", "", text, flags=re.I)
    text = re.split(r"(?<=[.!?])\s", text)[0].rstrip(".")
    return text[:140]


def mean_unit(vectors):
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.size == 0:
        return None
    mean = vectors.mean(axis=0)
    norm = np.linalg.norm(mean)
    return mean / norm if norm > 0 else None
