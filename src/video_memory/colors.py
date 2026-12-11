"""Name clothing colours from pixels and match them against colour words in a question."""
from __future__ import annotations

import re

import cv2
import numpy as np

# Basic colour names and the families a person might use for them ("olive" trousers are
# called green or khaki; navy is blue).
FAMILIES = {
    "black": {"black", "dark"},
    "white": {"white", "light"},
    "gray": {"gray", "grey", "silver"},
    "red": {"red", "maroon", "burgundy"},
    "orange": {"orange"},
    "yellow": {"yellow", "gold"},
    "green": {"green", "olive", "khaki"},
    "teal": {"teal", "turquoise", "cyan", "green", "blue"},
    "blue": {"blue", "navy", "denim"},
    "purple": {"purple", "violet", "lilac", "lavender"},
    "pink": {"pink", "magenta"},
    "brown": {"brown", "tan", "beige", "khaki"},
    "beige": {"beige", "tan", "khaki", "cream", "brown"},
    "khaki": {"khaki", "olive", "green", "beige", "tan", "brown"},
}
COLOR_WORDS = sorted({w for words in FAMILIES.values() for w in words} - {"dark", "light"}, key=len, reverse=True)
TOP_WORDS = r"top|shirt|t-?shirt|tee|blouse|jacket|coat|hoodie|sweater|sweatshirt|jumper|vest|cardigan|parka|uniform"
BOTTOM_WORDS = r"bottoms?|pants|trousers|jeans|shorts|skirt|leggings|slacks"
COLOR_PATTERN = "|".join(COLOR_WORDS)


def pixel_names(hsv):
    """Colour name per pixel (OpenCV HSV, uint8).

    Thresholds are loose on purpose: surveillance footage is dim and washed out, so a
    navy top often has saturation ~0.3 and brightness ~0.3.
    """
    h = hsv[..., 0].astype(np.int16)
    s = hsv[..., 1].astype(np.float32) / 255
    v = hsv[..., 2].astype(np.float32) / 255
    names = np.full(h.shape, "gray", dtype=object)
    colored = (s >= 0.18) & (v >= 0.2)
    hue_names = np.select(
        [(h < 6) | (h >= 168), h < 18, h < 32, h < 80, h < 97, h < 128, h < 148, h < 168],
        ["red", "orange", "yellow", "green", "teal", "blue", "purple", "pink"], "red")
    names = np.where(colored, hue_names, names)
    # Dark warm colours read as brown, pale warm ones as beige.
    names = np.where(colored & (h < 30) & (h >= 6) & (v < 0.5), "brown", names)
    names = np.where(colored & (h >= 8) & (h < 30) & (s < 0.4) & (v >= 0.6), "beige", names)
    # Dull yellow-green: olive / khaki trousers.
    names = np.where((s >= 0.1) & (s < 0.35) & (h >= 18) & (h < 45) & (v >= 0.2) & (v < 0.6), "khaki", names)
    names = np.where(v < 0.2, "black", names)
    names = np.where((s < 0.15) & (v > 0.75), "white", names)
    return names


def region_colors(image, box, mask=None, parts=((0.15, 0.5), (0.5, 0.92)), top_k=2):
    """Dominant colour names of the upper and lower body: [[(name, share), ...], [...]]."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
    if x2 - x1 < 3 or y2 - y1 < 6:
        return [[], []]
    crop = image[y1:y2, x1:x2]
    region = None
    if mask is not None:
        region = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)[y1:y2, x1:x2] > 0
        if region.mean() < 0.15:
            region = None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Brighten dim crops (gain capped at 3) so a dark navy top is not read as black.
    bright = np.percentile(hsv[..., 2], 95)
    gain = min(3.0, 230.0 / max(bright, 1.0))
    if gain > 1.05:
        hsv[..., 2] = np.clip(hsv[..., 2].astype(np.float32) * gain, 0, 255).astype(np.uint8)
    names = pixel_names(hsv)
    rows = crop.shape[0]
    out = []
    for top, bottom in parts:
        a, b = int(rows * top), max(int(rows * bottom), int(rows * top) + 1)
        part = names[a:b]
        if region is not None:
            part = part[region[a:b]]
        part = part.ravel()
        if part.size == 0:
            out.append([])
            continue
        values, counts = np.unique(part, return_counts=True)
        order = np.argsort(-counts)[:top_k]
        out.append([(str(values[i]), round(float(counts[i] / part.size), 3)) for i in order])
    return out


def merge_colors(observations):
    """Average colour shares over several views of the same person."""
    totals = [{}, {}]
    for colors in observations:
        for part, rows in enumerate(colors):
            for name, share in rows:
                totals[part][name] = totals[part].get(name, 0.0) + share
    out = []
    for part in totals:
        total = sum(part.values()) or 1.0
        out.append(sorted(((k, round(v / total, 3)) for k, v in part.items()), key=lambda kv: -kv[1])[:3])
    return out


def query_colors(text):
    """Colour requirements in a description: [(part, colour word)], part in top/bottom/any."""
    text = text.lower()
    wanted = []
    used = set()
    for match in re.finditer(rf"\b({COLOR_PATTERN})(?:\s+\w+)?\s+({TOP_WORDS}|{BOTTOM_WORDS})\b", text):
        part = "top" if re.fullmatch(TOP_WORDS, match.group(2)) else "bottom"
        wanted.append((part, match.group(1)))
        used.add(match.start(1))
    for match in re.finditer(rf"\b({TOP_WORDS}|{BOTTOM_WORDS})\s+(?:is\s+|in\s+)?({COLOR_PATTERN})\b", text):
        part = "top" if re.fullmatch(TOP_WORDS, match.group(1)) else "bottom"
        wanted.append((part, match.group(2)))
        used.add(match.start(2))
    for match in re.finditer(rf"\b({COLOR_PATTERN})\b", text):
        if match.start(1) not in used:
            wanted.append(("any", match.group(1)))
    return wanted


def color_match(wanted, colors):
    """Score in [0, 1]: how well measured colours fit the requested ones (None: nothing asked)."""
    if not wanted:
        return None
    scores = []
    for part, word in wanted:
        regions = {"top": [0], "bottom": [1], "any": [0, 1]}[part]
        best = 0.0
        for index in regions:
            for name, share in colors[index] if index < len(colors) else []:
                if word in FAMILIES.get(name, {name}):
                    best = max(best, min(1.0, share / 0.35))
        scores.append(best)
    return float(np.mean(scores))
