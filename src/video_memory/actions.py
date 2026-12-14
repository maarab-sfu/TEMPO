"""Recognise short actions from a close-up of one person: sitting down, picking something up, going through a door.

The rest of the memory looks once per second, but putting a bag down takes about half a second. So here one person is
seen at 8 pictures per second, cut out large enough to see their hands.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.object_history import video as videos

# In this order in the network. The words are those of the answers.
ACTIONS = ("sits down", "stands up", "uses a phone in the hand", "talks on a phone", "talks to another person",
           "reads a document", "puts down an object", "picks up an object", "comes in through a door",
           "goes out through a door")
WEIGHTS = Path(__file__).resolve().parents[2] / "models" / "actions.safetensors"
FRAMES = 16      # pictures in a close-up
SECONDS = 2.0    # ... spread over this long
SIDE = 256       # pixels
WIDTH = 1280     # the video is brought to this width first, as in training
LASTING = {"uses a phone in the hand", "talks on a phone", "talks to another person", "reads a document"}
# Least probability to report an action that nobody asked about: about three in four are right on the development video.
# The other five are too rare: even above 0.95 most reports of picking up, putting down or using a door were false.
LIMITS = {"sits down": 0.9, "stands up": 0.9, "uses a phone in the hand": 0.9, "talks to another person": 0.9,
          "reads a document": 0.4}
MOMENT_LIMIT = 0.5   # ... and to name the most likely action when somebody asks about one moment
MIN_HEIGHT = 50  # pixels at WIDTH: smaller people are not judged
ROOM = 1.5       # the square is this much larger than the person: things they reach for must be inside


def window(boxes):
    """One square (x, y, side) around a person for a whole close-up: a fixed view, so that movement stays visible."""
    boxes = np.asarray(boxes, dtype=float)
    x1, y1 = np.percentile(boxes[:, :2], 10, axis=0)
    x2, y2 = np.percentile(boxes[:, 2:], 90, axis=0)
    tall = np.median(boxes[:, 3] - boxes[:, 1])
    side = max(ROOM * tall, 1.15 * (x2 - x1), 1.15 * (y2 - y1), 32.0)
    return (x1 + x2 - side) / 2, (y1 + y2 - side) / 2, side


def cut(image, square, side=SIDE):
    """The square as a picture; what lies outside the frame is black."""
    x, y, size = square
    scale = side / size
    return cv2.warpAffine(image, np.float32([[scale, 0, -x * scale], [0, scale, -y * scale]]), (side, side),
                          flags=cv2.INTER_LINEAR)


def closeups(info, moments):
    """The close-ups around some moments: uint8 [moment, frame, 3, side, side].

    ``moments``: [(time, rows)], rows being [time, x1, y1, x2, y2] of the person near that time, in video pixels.
    """
    size = videos.processing_size(info, WIDTH)
    scale = size[0] / info.width
    out = np.zeros((len(moments), FRAMES, SIDE, SIDE, 3), np.uint8)
    wanted = {}
    for number, (t, rows) in enumerate(moments):
        near = [r[1:5] for r in rows if abs(r[0] - t) <= SECONDS / 2] or [min(rows, key=lambda r: abs(r[0] - t))[1:5]]
        square = window(np.asarray(near, dtype=float) * scale)
        for k, moment in enumerate(np.linspace(t - SECONDS / 2, t + SECONDS / 2, FRAMES, endpoint=False)):
            wanted.setdefault(info.frame_at(moment), []).append((number, k, square))
    for frame, image in videos.iter_frames(info, sorted(wanted), size):
        for number, k, square in wanted[frame]:
            out[number, k] = cut(image, square)[..., ::-1]
    return out.transpose(0, 1, 4, 2, 3)


class ActionRecogniser:
    """How sure the network is of each of ``ACTIONS`` around a moment.

    It is on the graphics card only while it looks: next to SAM 3.1 and Qwen, 16 GB would overflow, and then every
    model becomes several times slower.
    """

    def __init__(self, weights=WEIGHTS):
        if not Path(weights).is_file():
            raise FileNotFoundError(f"{weights} is missing: train it with scripts/train_actions.py.")
        self.network = Network(len(ACTIONS), weights=weights).eval()

    def __call__(self, info, moments, batch=8, together=48):
        """[moment, action] -> 0..1. ``moments`` as in ``closeups``; in time order, frames are read only once."""
        import torch

        out = [np.zeros((0, len(ACTIONS)))]
        torch.cuda.empty_cache()
        self.network.cuda()
        try:
            for first in range(0, len(moments), together):
                pictures = torch.from_numpy(closeups(info, moments[first:first + together]).copy())
                for start in range(0, len(pictures), batch):
                    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
                        out.append(self.network(pictures[start:start + batch].cuda()).float().sigmoid().cpu().numpy())
        finally:
            self.network.cpu()
            torch.cuda.empty_cache()
        return np.concatenate(out)


def at_moment(recogniser, info, rows, t):
    """The most likely of all ten actions at ``t``, or None. ``rows`` as in ``moments_of``, in video pixels."""
    near = [r[:5] for r in rows if abs(r[0] - t) <= 3]
    if not near or min(abs(r[0] - t) for r in near) > 1.5:
        return None
    sure = recogniser(info, [(t + d, near) for d in (-0.5, 0.0, 0.5)]).mean(axis=0)
    return ACTIONS[int(np.argmax(sure))] if sure.max() >= MOMENT_LIMIT else None


# -- from probabilities to a timeline ------------------------------------------------------

def moments_of(rows, width, step=1.0):
    """[(time, rows)] at which one person can be judged: ``rows`` [time, x1, y1, x2, y2, ...] in pixels of ``width``."""
    rows, out, last = sorted(r[:5] for r in rows), [], -1e9
    for row in rows:
        if row[0] - last >= step - 0.01 and (row[4] - row[2]) * WIDTH / width >= MIN_HEIGHT:
            out.append((row[0], [r for r in rows if abs(r[0] - row[0]) <= 3]))
            last = row[0]
    return out


def timeline(times, probabilities, limits, gap=4.0, apart=3.0):
    """[(start, end, action, how sure)] of one person, in time order.

    ``times`` [n] about a second apart, ``probabilities`` [n, action], ``limits`` {action: least probability}; an action
    without a limit is never reported. Short actions are the moments of highest probability, at least ``apart`` seconds
    from each other; lasting ones are stretches of at least two moments, joined over gaps of up to ``gap`` seconds.
    """
    times, out = np.asarray(times, float), []
    for action, limit in limits.items():
        sure = np.asarray(probabilities, float)[:, ACTIONS.index(action)]
        above = np.flatnonzero(sure >= limit)
        if action in LASTING:
            runs = []
            for k in above:
                if runs and times[k] - times[runs[-1][-1]] <= gap:
                    runs[-1].append(k)
                else:
                    runs.append([k])
            out += [(float(times[r[0]]), float(times[r[-1]]), action, float(sure[r].mean())) for r in runs if len(r) > 1]
        else:
            taken = []
            for k in sorted(above, key=lambda k: -sure[k]):
                if all(abs(times[k] - times[j]) >= apart for j in taken):
                    taken.append(k)
                    out.append((float(times[k]), float(times[k]), action, float(sure[k])))
    return sorted(out)


# -- the network ---------------------------------------------------------------------------

BACKBONE = "facebook/vjepa2-vitl-fpc16-256-ssv2"  # V-JEPA 2 ViT-L, MIT licence, already tuned on hand actions (SSv2)


def Network(actions, open_layers=0, weights=None):
    """V-JEPA 2 with a new last layer. ``open_layers``: how many of its layers may learn."""
    import torch
    from safetensors.torch import load_file, save_file
    from transformers import VJEPA2ForVideoClassification

    class ActionNetwork(torch.nn.Module):
        def __init__(self):
            super().__init__()
            whole = VJEPA2ForVideoClassification.from_pretrained(BACKBONE, dtype=torch.float32, attn_implementation="sdpa")
            self.encoder, self.pooler = whole.vjepa2.encoder, whole.pooler
            self.head = torch.nn.Linear(whole.config.hidden_size, actions)
            self.encoder.requires_grad_(False)
            self.open = len(self.encoder.layer) - open_layers
            for layer in self.encoder.layer[self.open:]:
                layer.requires_grad_(True)
            self.encoder.layernorm.requires_grad_(open_layers > 0)
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1), persistent=False)
            self.register_buffer("spread", torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1), persistent=False)

        def forward(self, pictures):
            """uint8 [close-ups, frames, 3, side, side] -> one score per action."""
            x = (pictures.float() / 255 - self.mean) / self.spread
            with torch.no_grad():
                x = self.encoder.embeddings(x)
                for layer in self.encoder.layer[:self.open]:
                    x = layer(x)[0]
            for layer in self.encoder.layer[self.open:]:
                x = layer(x)[0]
            return self.head(self.pooler(self.encoder.layernorm(x)))

        def save(self, path):
            """Only what was learned: the rest is the published model."""
            learned = {n for n, p in self.named_parameters() if p.requires_grad}
            save_file({n: v.contiguous().half() for n, v in self.state_dict().items() if n in learned}, str(path))

    network = ActionNetwork()
    if weights:
        missing = network.load_state_dict(load_file(str(weights)), strict=False)
        if missing.unexpected_keys:
            raise ValueError(f"{weights} does not fit this network: {missing.unexpected_keys[:3]}")
    return network
