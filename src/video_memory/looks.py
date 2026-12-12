"""What tells two similar-looking people apart: sleeves, headgear, hair, man or woman.

A re-identification fingerprint says "dark top, dark trousers"; it hardly notices that one person
has short sleeves and headphones and the other a cap. So the vision model answers the same short
list of yes/no questions about every piece of track. The probabilities are compared, not the
yes/no: a blurry cap that scores 0.5 every time is still different from no cap at all.
"""
from __future__ import annotations

import re

import cv2
import numpy as np
from PIL import Image

from src.video_memory.identity import view_quality

QUESTIONS = (
    "Is this person a man?",
    "Is this person a woman?",
    "Is this person wearing a short-sleeved top, with bare forearms?",
    "Is this person wearing a cap with a brim?",
    "Is this person wearing a knitted beanie hat?",
    "Is this person wearing big headphones over the head?",
    "Is this person wearing a hood up over the head?",
    "Does this person have long hair, past the shoulders?",
    "Is this person bald or almost bald?",
    "Does this person have a beard?",
    "Does this person have grey or white hair?",
    "Is this person carrying a backpack?",
    "Is this person wearing glasses?",
    "Is the top or jacket of this person black?",
    "Is this person wearing blue jeans?",
    "Is this person wearing camouflage clothing?",
)
VIEWS = 3            # photos of a piece shown together
MIN_QUALITY = 0.25   # smaller or cut-off views are not worth asking about
MARGIN = 0.06        # context around the box, in box heights
HEIGHT = 336         # pixels


def choose(track, size):
    """The best view from the start, the middle and the end of a track."""
    rows = track.observations
    quality = view_quality([o.box for o in rows], size, tall=0.35) * np.array([o.score for o in rows])
    edges = np.linspace(0, len(rows), min(VIEWS, len(rows)) + 1).astype(int)
    best = [a + int(np.argmax(quality[a:b])) for a, b in zip(edges, edges[1:])]
    return [rows[i] for i in best if quality[i] > MIN_QUALITY]


def crop(image, box):
    x1, y1, x2, y2 = (max(0, int(v)) for v in box)
    margin = int(MARGIN * (y2 - y1))
    return image[max(0, y1 - margin):y2 + margin, max(0, x1 - margin):x2 + margin].copy()


def side_by_side(crops):
    """BGR crops of one person as a single picture, white lines in between."""
    cells = []
    for image in crops:
        width = max(28, round(image.shape[1] * HEIGHT / image.shape[0]))
        cells += [cv2.resize(image, (width, HEIGHT), interpolation=cv2.INTER_CUBIC),
                  np.full((HEIGHT, 8, 3), 255, np.uint8)]
    return Image.fromarray(cv2.cvtColor(np.hstack(cells[:-1]), cv2.COLOR_BGR2RGB))


# Words of a question -> (question number, what to call it, how little counts against somebody).
# "Hoodie" does not mean the hood is up, so somebody without a hood up only loses half.
ASKED = (
    (r"\b(?:wom[ae]n|female|lady|ladies|girls?|she|her)\b", 1, "a woman", 0.3),
    (r"\b(?:m[ae]n|male|guys?|boys?|gentlem[ae]n|he|him)\b", 0, "a man", 0.3),
    (r"\bshort[- ]sleeve", 2, "short sleeves", 0.0),
    (r"\b(?:t-?shirt|tee)\b", 2, "a t-shirt", 0.3),
    (r"\bcaps?\b", 3, "a cap", 0.0),
    (r"\bbeanie\b", 4, "a beanie", 0.0),
    (r"\b(?:headphones?|headset)\b", 5, "headphones", 0.0),
    (r"\b(?:hood|hooded)\b", 6, "a hood", 0.0),
    (r"\bhoodie\b", 6, "a hoodie", 0.5),
    (r"\blong(?:[- ]\w+)?[- ]hair", 7, "long hair", 0.0),
    (r"\bbald", 8, "a bald head", 0.0),
    (r"\bbeard", 9, "a beard", 0.0),
    (r"\b(?:gr[ea]y|white|silver)[- ]hair", 10, "grey hair", 0.0),
    (r"\b(?:backpack|rucksack)\b", 11, "a backpack", 0.3),
    (r"\b(?:sun)?glasses\b", 12, "glasses", 0.3),
    (r"\bblack (?:leather |short[- ]sleeved? |long[- ]sleeved? )?(?:top|jacket|coat|t-?shirt|shirt|hoodie|sweater)\b",
     13, "a black top", 0.0),
    (r"\bblue jeans\b", 14, "blue jeans", 0.0),
    (r"\bcamo", 15, "camouflage clothes", 0.0),
)
CLEAR = 0.2  # a detail must stand out at least this much from the usual answer to count as present


def asked_details(phrase):
    """[(question number, name, floor)] for the details a description mentions."""
    found = {}
    for pattern, number, name, floor in ASKED:
        if re.search(pattern, (phrase or "").lower()) and number not in found:
            found[number] = (number, name, floor)
    return list(found.values())


def of_people(people):
    """{identity: answers averaged over all their tracks, longer tracks counting more}."""
    rows = {}
    for person in people:
        if person.get("looks"):
            rows.setdefault(person["identity"], []).append((np.sqrt(person["observations"]), person["looks"]))
    return {i: np.average([r for _, r in found], axis=0, weights=[w for w, _ in found]) for i, found in rows.items()}


def match(asked, looks):
    """{identity: {name: 0..1}}: who has each detail, compared with everybody else in the video.

    The model says 0.55 for a small cap and 0.1 for none, so the answers are read on the scale of
    this video: 0 is the usual answer, 1 that of the people who have the detail most clearly."""
    if not asked or not looks:
        return {}
    table = np.stack(list(looks.values()))
    out = {identity: {} for identity in looks}
    for number, name, floor in asked:
        usual, top = np.median(table[:, number]), np.percentile(table[:, number], 95)
        low = min(usual, 0.5)  # when most people have it (men, black tops), "usual" is not "no"
        for identity, row in looks.items():
            value = float(np.clip((row[number] - low) / max(top - low, CLEAR), 0, 1))
            out[identity][name] = round(max(floor, value), 3)
    return out
