"""Teach V-JEPA 2 the ten MEVA actions on close-ups of one person, and check it on days and cameras it has not seen.

    python scripts/make_action_clips.py --split train
    python scripts/make_action_clips.py --split val
    python scripts/train_actions.py                      # -> models/actions.safetensors
    python scripts/train_actions.py --qwen               # the same validation close-ups shown to Qwen2.5-VL-3B

Validation: average precision of every action, and multiple choice as in the questions of make_questions.py (the right
action among three others that do not happen then), averaged over the actions so that frequent ones do not dominate.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from make_action_clips import NAMES, OUT as DATA  # noqa: E402
from make_questions import ACTIONS  # noqa: E402
from src.video_memory.actions import FRAMES, SIDE, Network  # noqa: E402

RESULTS = ROOT / "outputs" / "actions"


class Closeups(torch.utils.data.Dataset):
    """(pictures as uint8 [frames, 3, side, side], answers) of one split."""

    def __init__(self, split, change=False):
        # One file for all pictures, read from disk as needed: it does not fit in memory.
        self.path, self.change, self.data = DATA / f"{split}.bin", change, None
        sizes, answers = [], []
        fresh = not self.path.is_file()
        with open(self.path.with_suffix(".part") if fresh else os.devnull, "wb") as out:
            for path in sorted((DATA / split).glob("*.npz")):
                with np.load(path) as stored:
                    sizes.append(stored["sizes"])
                    answers.append(stored["answers"])
                    if fresh:
                        out.write(stored["data"].tobytes())
        if fresh:
            self.path.with_suffix(".part").replace(self.path)
        self.ends, self.answers = np.concatenate([[0], np.cumsum(np.concatenate(sizes).astype(np.int64))]), np.concatenate(answers)
        if self.path.stat().st_size != self.ends[-1]:
            raise RuntimeError(f"{self.path} does not fit the close-ups in {DATA / split}: delete it.")

    def __len__(self):
        return len(self.answers)

    def pictures(self, index):
        if self.data is None:
            self.data = np.memmap(self.path, np.uint8, "r")
        return np.stack([cv2.imdecode(np.array(self.data[self.ends[k]:self.ends[k + 1]]), cv2.IMREAD_COLOR)
                         for k in range(index * FRAMES, (index + 1) * FRAMES)])[..., ::-1]

    def __getitem__(self, index):
        pictures = self.pictures(index)
        if self.change:  # mirror, shift and zoom a little, change the light; the same for the whole close-up
            if random.random() < 0.5:
                pictures = pictures[:, :, ::-1]
            size = random.randint(round(0.75 * SIDE), SIDE)
            x, y = random.randint(0, SIDE - size), random.randint(0, SIDE - size)
            low, gain = random.uniform(-20, 20), random.uniform(0.8, 1.2)
            pictures = np.stack([cv2.resize(p, (SIDE, SIDE)) for p in pictures[:, y:y + size, x:x + size]])
            pictures = np.clip(np.arange(256) * gain + low, 0, 255).astype(np.uint8)[pictures]
        return torch.from_numpy(pictures.transpose(0, 3, 1, 2).copy()), torch.from_numpy(self.answers[index])


def average_precision(score, right):
    order = np.argsort(-score)
    hits = right[order]
    return float((np.cumsum(hits) / np.arange(1, len(hits) + 1))[hits].mean()) if hits.any() else float("nan")


def choices(answers, seed=0):
    """[(close-up, right action, [the right and three wrong actions])], the same for every method."""
    rng, out = random.Random(seed), []
    for index, row in enumerate(answers):
        for right in np.flatnonzero(row == 1):
            wrong = [k for k in range(len(NAMES)) if row[k] == 0]
            if len(wrong) >= 3:
                options = [int(right), *rng.sample(wrong, 3)]
                rng.shuffle(options)
                out.append((index, int(right), options))
    return out


def check(scores, answers, ask=None):
    """Scores [close-up, action]; ``ask`` maps a choice to its picked action if a method has no scores."""
    asked = choices(answers)
    picked = ask or {n: options[int(np.argmax(scores[index][options]))] for n, (index, _, options) in enumerate(asked)}
    out = {}
    for k, name in enumerate(NAMES):
        mine = [n for n, (_, right, _) in enumerate(asked) if right == k and n in picked]
        known = answers[:, k] >= 0
        out[ACTIONS[name]] = {
            "n": len(mine), "choice": 100 * float(np.mean([picked[n] == k for n in mine])) if mine else float("nan"),
            "ap": 100 * average_precision(scores[known, k], answers[known, k] == 1) if scores is not None else float("nan")}
    out["mean"] = {"n": len(picked), **{m: float(np.nanmean([row[m] for row in out.values()])) for m in ("choice", "ap")}}
    return out


def show(result):
    print(f"{'':28}{'n':>6}{'choice':>8}{'AP':>7}")
    for name, row in result.items():
        print(f"{name:28}{row['n']:6}{row['choice']:8.1f}{row['ap']:7.1f}", flush=True)


def batches(data, order, size, ahead=4):
    """Batches of the close-ups in ``order``, prepared by threads: on Windows every loading process costs gigabytes."""
    groups = deque(order[k:k + size] for k in range(0, len(order), size))
    with ThreadPoolExecutor(8) as pool:
        waiting = deque()
        while groups or waiting:
            while groups and len(waiting) < ahead:
                waiting.append([pool.submit(data.__getitem__, int(i)) for i in groups.popleft()])
            items = [job.result() for job in waiting.popleft()]
            yield torch.stack([x for x, _ in items]), torch.stack([y for _, y in items])


def predict(network, data, batch=16):
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
        return torch.cat([network(x.cuda()).float().sigmoid().cpu() for x, _ in batches(data, range(len(data)), batch)]).numpy()


def train(args):
    RESULTS.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    random.seed(0)
    data, held = Closeups("train", change=True), Closeups("val")
    print(len(data), "to learn from,", len(held), "to check;", {ACTIONS[n]: int((data.answers[:, k] == 1).sum())
                                                               for k, n in enumerate(NAMES)}, flush=True)
    network = Network(len(NAMES), open_layers=args.layers).cuda()
    # Rare actions are drawn more often, at most ten times as often as the most frequent one.
    count = np.maximum((data.answers == 1).sum(axis=0), 1)
    worth = np.clip(count.max() / count, 1, 10)
    drawn = np.where((data.answers == 1).any(axis=1), ((data.answers == 1) * worth).max(axis=1), 3.0)
    steps = args.per_epoch // args.batch
    new = [p for n, p in network.named_parameters() if p.requires_grad and n.startswith("head")]
    old = [p for n, p in network.named_parameters() if p.requires_grad and not n.startswith("head")]
    rates = [args.rate * 10, args.rate]
    optimizer = torch.optim.AdamW([{"params": new, "lr": rates[0]}, {"params": old, "lr": rates[1]}], weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, rates, total_steps=args.epochs * steps, pct_start=0.1)
    # After a crash the same command goes on from the last finished round.
    kept, first, best, final = RESULTS / f"{args.out.stem}.resume.pt", 1, -1.0, None
    if kept.is_file():
        state = torch.load(kept, map_location="cpu", weights_only=False)
        for p, value in zip([*new, *old], state["learned"]):
            p.data.copy_(value)
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        first, best, final = state["epoch"] + 1, state["best"], state["final"]
        del state
        print(f"going on from round {first}", flush=True)
    begun = time.perf_counter()
    for epoch in range(first, args.epochs + 1):
        order = list(torch.utils.data.WeightedRandomSampler(drawn, steps * args.batch,
                                                            generator=torch.Generator().manual_seed(epoch)))
        started, total = time.perf_counter(), 0.0
        network.train()
        for step, (pictures, answers) in enumerate(batches(data, order, args.batch), start=1):
            answers = answers.cuda()
            with torch.autocast("cuda", torch.bfloat16):
                guess = network(pictures.cuda(non_blocking=True))
            known = answers >= 0
            loss = torch.nn.functional.binary_cross_entropy_with_logits(guess.float()[known], answers[known].float())
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*new, *old], 1.0)
            optimizer.step()
            schedule.step()
            total += loss.item()
            if step % 10 == 0:
                done = (epoch - 1 + step / steps) / args.epochs
                left = (time.perf_counter() - begun) * (1 - done) / (done - (first - 1) / args.epochs) / 60
                (RESULTS / "progress.txt").write_text(f"{100 * done:.1f} {left:.0f} {epoch} {args.epochs}", encoding="utf-8")
        network.eval()
        result = check(predict(network, held), held.answers)
        print(f"epoch {epoch}: loss {total / steps:.3f}, choice {result['mean']['choice']:.1f}, "
              f"AP {result['mean']['ap']:.1f}, {time.perf_counter() - started:.0f} s", flush=True)
        if result["mean"]["ap"] > best:
            best = result["mean"]["ap"]
            network.save(args.out)
            final = result
        torch.save({"learned": [p.data.cpu() for p in (*new, *old)], "optimizer": optimizer.state_dict(),
                    "schedule": schedule.state_dict(), "epoch": epoch, "best": best, "final": final},
                   kept.with_suffix(".part"))
        kept.with_suffix(".part").replace(kept)
    show(final)
    (RESULTS / f"val_{args.out.stem}.json").write_text(json.dumps(final, indent=1), encoding="utf-8")
    kept.unlink()


def qwen(batch=12, pictures=8):
    """Qwen2.5-VL-3B on the same close-ups: which of the four actions?"""
    from PIL import Image
    from src.video_memory.build import Models

    vlm, held = Models().get("vlm"), Closeups("val")
    asked, picked, rng = choices(held.answers), {}, random.Random(0)
    counts = {}
    for n in rng.sample(range(len(asked)), len(asked)):  # up to 60 of each action
        right = asked[n][1]
        counts[right] = counts.get(right, 0) + 1
        if counts[right] > 60:
            continue
        index, _, options = asked[n]
        shown = [Image.fromarray(p) for p in held.pictures(index)[:: FRAMES // pictures]]
        listed = "\n".join(f"{chr(65 + k)}. {ACTIONS[NAMES[o]]}" for k, o in enumerate(options))
        content = [*({"type": "image"} for _ in shown), {"type": "text", "text":
                   "These pictures follow one person, in the middle, for two seconds. What does this person do?\n"
                   f"{listed}\nAnswer with the option's letter only."}]
        prompt = vlm.processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                   add_generation_prompt=True)
        inputs = vlm.processor(text=[prompt], images=shown, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            logits = vlm.model(**inputs, logits_to_keep=1).logits[0, -1]
        letters = [vlm.processor.tokenizer.encode(chr(65 + k), add_special_tokens=False)[0] for k in range(4)]
        picked[n] = options[int(logits[letters].argmax())]
    result = check(None, held.answers, picked)
    show(result)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "val_qwen.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--qwen", action="store_true")
    parser.add_argument("--layers", type=int, default=4, help="how many of the 24 layers may change")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--per-epoch", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--rate", type=float, default=3e-5)
    parser.add_argument("--out", type=Path, default=ROOT / "models" / "actions.safetensors")
    args = parser.parse_args()
    qwen() if args.qwen else train(args)


if __name__ == "__main__":
    main()
