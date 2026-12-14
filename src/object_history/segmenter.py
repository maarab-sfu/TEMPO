"""SAM 3.1 wrapper used for text detection and multi-object video tracking.

Only this module imports ``muggled_sam``. Everything downstream works with the
plain :class:`Detection` records, so the rest of the pipeline can be tested with
a fake segmenter.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from pathlib import Path

import numpy as np

from src.object_history.geometry import box_iou

DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[2] / "models" / "sam3.1_multiplex.pt"


@dataclass
class Detection:
    """A detection in processed-image pixels with a mask stored at ``grid`` scale."""

    box: tuple
    score: float
    mask: np.ndarray | None = None


@dataclass
class TrackState:
    count: int
    prompt_memory: object
    recent: deque = field(default_factory=lambda: deque(maxlen=6))


class Sam31Segmenter:
    """Detection and tracking with a local SAM 3.1 multiplex checkpoint."""

    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, resolution=1008, device="cuda"):
        import torch
        from muggled_sam.make_sam import make_sam_from_state_dict

        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"SAM 3.1 checkpoint not found: {checkpoint}. Download sam3.1_multiplex.pt "
                "from Meta's SAM 3 release into the models/ folder."
            )
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. SAM 3.1 tracking needs an NVIDIA GPU.")
        self.torch = torch
        self.dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        self.device = device
        self.resolution = resolution
        # mmap reads the 3.5 GB from disk as needed. Otherwise they are in RAM twice, more than Docker on Windows gets.
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        model = make_sam_from_state_dict(weights).eval().to(device=device, dtype=self.dtype)
        del weights
        self.detector = model.get_detector_context()
        self.tracker = model.get_tracking_context()
        self.interactive = model.get_interactive_context()
        if not hasattr(self.tracker, "step_video_masking_multiplex"):
            raise ValueError("Use the SAM 3.1 multiplex checkpoint (sam3.1_multiplex.pt).")

    # -- encoding and detection -------------------------------------------------

    def encode(self, image):
        with self.torch.inference_mode():
            return self.detector.encode_image(image, self.resolution)

    def detect(self, encoding, prompt, threshold, image_size, grid, duplicate_iou=0.8):
        """Text-prompted detections, highest score first, near-duplicates removed."""
        torch = self.torch
        from torch.nn.functional import interpolate

        width, height = image_size
        grid_size = (max(1, round(height * grid)), max(1, round(width * grid)))
        with torch.inference_mode():
            exemplars = self.detector.encode_exemplars(encoding, text=prompt)
            masks, boxes, scores, _ = self.detector.generate_detections(
                encoding, exemplars, detection_filter_threshold=threshold,
            )
            if scores.numel() == 0:
                return []
            order = scores[0].argsort(descending=True)
            logits = masks[0, order].unsqueeze(1).float()
            low = (interpolate(logits, size=grid_size, mode="bilinear", align_corners=False)[:, 0] > 0)
            low = low.cpu().numpy()
            boxes = boxes[0, order].float().reshape(-1, 4).cpu().numpy() * [width, height, width, height]
            scores = scores[0, order].float().cpu().numpy()
        kept = []
        for box, score, mask in zip(boxes, scores, low):
            if not math.isfinite(float(score)):
                continue
            box = tuple(float(v) for v in np.clip(box, 0, [width, height, width, height]))
            if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                continue
            if any(box_iou(box, other.box) >= duplicate_iou for other in kept):
                continue
            kept.append(Detection(box, float(score), mask))
        return kept

    # -- tracking -------------------------------------------------------------

    def _seed_logits(self, encoding, boxes, image_size):
        torch = self.torch
        width, height = image_size
        seeds = []
        with torch.inference_mode():
            for box in boxes:
                x1, y1, x2, y2 = box
                prompt = self.interactive.encode_prompts(
                    [[(x1 / width, y1 / height), (x2 / width, y2 / height)]], [], [],
                )
                candidates, predicted_iou = self.interactive.generate_masks(encoding, prompt)
                best = int(predicted_iou[0].argmax())
                seeds.append(candidates[:, best:best + 1])
        return torch.cat(seeds, dim=0)

    def start_track(self, encoding, boxes, image_size, grid):
        """Seed one multiplexed track per box. Returns the state and the seed masks."""
        logits = self._seed_logits(encoding, boxes, image_size)
        with self.torch.inference_mode():
            memory = self.tracker.encode_prompt_memory_from_mask(encoding, logits)
        state = TrackState(len(boxes), memory)
        return state, self._to_grid(logits, image_size, grid)

    def step_track(self, state, encoding, image_size, grid):
        """Advance every tracked object by one frame.

        Returns a list of (mask, box or None, presence score) per object.
        """
        with self.torch.inference_mode():
            masks, _, pointers, presence = self.tracker.step_video_masking_multiplex(
                encoding, [state.prompt_memory], state.recent, num_multiplex_objects=state.count,
            )
            scores = presence.reshape(-1).float().cpu().tolist()
            grids = self._to_grid(masks, image_size, grid)
            if any(score > 0 for score in scores):
                state.recent.append(self.tracker.encode_frame_memory(encoding, masks, pointers, presence))
        results = []
        width, height = image_size
        for mask, score in zip(grids, scores):
            if score <= 0 or not mask.any():
                results.append((np.zeros_like(mask), None, float(score)))
                continue
            ys, xs = np.nonzero(mask)
            box = (xs.min() / grid, ys.min() / grid, (xs.max() + 1) / grid, (ys.max() + 1) / grid)
            box = (max(0.0, box[0]), max(0.0, box[1]), min(float(width), box[2]), min(float(height), box[3]))
            results.append((mask, box, float(score)))
        return results

    def _to_grid(self, logits, image_size, grid):
        from torch.nn.functional import interpolate

        width, height = image_size
        size = (max(1, round(height * grid)), max(1, round(width * grid)))
        with self.torch.inference_mode():
            return (interpolate(logits.float(), size=size, mode="bilinear", align_corners=False)[:, 0] > 0).cpu().numpy()
