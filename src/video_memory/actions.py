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
    """How sure the network is of each of ``ACTIONS`` around a moment."""

    def __init__(self, weights=WEIGHTS):
        if not Path(weights).is_file():
            raise FileNotFoundError(f"{weights} is missing: train it with scripts/train_actions.py.")
        self.network = Network(len(ACTIONS), weights=weights).cuda().eval()

    def __call__(self, info, moments, batch=8):
        """[moment, action] -> 0..1. ``moments`` as in ``closeups``."""
        import torch

        out = [np.zeros((0, len(ACTIONS)))]
        for start in range(0, len(moments), batch):
            pictures = torch.from_numpy(closeups(info, moments[start:start + batch]).copy()).cuda()
            with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
                out.append(self.network(pictures).float().sigmoid().cpu().numpy())
        return np.concatenate(out)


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
