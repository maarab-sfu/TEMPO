"""Compare TEMPO's Qwen and Ollama's Gemma on the same saved video frames."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen


CASES = {
    "yellow-ball-dog": (
        (436, 454, 472, 488, 506, 524),
        "What happens to the yellow ball?",
    ),
    "blue-ball-reentry": (
        # Clip 2623954636: held, tossed, leaves at the top, then comes back down.
        (496, 504, 506, 507, 514, 519, 520, 524),
        "What happens to the blue ball around 17 seconds?",
    ),
}
QWEN_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
GEMMA_MODEL = "gemma4:12b-it-q4_K_M"
MAX_NEW_TOKENS = 192


def load_frames(directory, indices, extension, fps):
    return [
        {
            "source_frame_index": index,
            "timestamp": index / fps,
            "image_path": str((directory / f"{index:08d}.{extension}").resolve()),
            "is_clean": True,
        }
        for index in indices
    ]


def make_prompt(frames, question):
    legend = "; ".join(
        f"image {number} = frame {frame['source_frame_index']:08d} ({frame['timestamp']:.3f} s)"
        for number, frame in enumerate(frames, start=1)
    )
    return (
        f"The images are ordered chronologically. {legend}.\n"
        f"Question: {question}\n"
        "Answer concisely. State what is directly visible and cite the source frame IDs "
        "that show it. If an object or its carrier goes out of view or becomes occluded, "
        "identify the last clear observation and cite any frames showing the loss of "
        "visibility. If a continuation is plausible and helps answer the question, "
        "state it separately as an inference. A frame where the object is hidden "
        "cannot directly confirm its state. Do not invent an exit, return, or action "
        "when the images are inconclusive."
    )


def ollama_generate(model, prompt, images, keep_alive):
    payload = {
        "model": model,
        "prompt": prompt,
        "images": images,
        "stream": False,
        "think": False,
        "keep_alive": keep_alive,
        "options": {"temperature": 0, "num_ctx": 8192, "num_predict": MAX_NEW_TOKENS},
    }
    request = Request(
        "http://localhost:11434/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=300) as response:
            result = json.load(response)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise ValueError(f"Ollama HTTP {exc.code}: {detail}") from exc
    answer = result.get("response", "").strip()
    if not answer:
        raise ValueError("Ollama returned an empty answer.")
    return answer, {
        "model_load_seconds": result.get("load_duration", 0) / 1e9,
        "done_reason": result.get("done_reason"),
    }


def run(args):
    frames = load_frames(args.frames_dir, args.frame_ids, args.extension, args.fps)
    frame_bytes = [Path(frame["image_path"]).read_bytes() for frame in frames]
    prompt = make_prompt(frames, args.question)
    init_seconds = None

    if args.backend == "qwen":
        from src.reasoning.vlm import VisionLanguageModel

        model_name = args.model or QWEN_MODEL
        started = perf_counter()
        model = VisionLanguageModel(model_name=model_name)
        init_seconds = round(perf_counter() - started, 3)
    else:
        model_name = args.model or GEMMA_MODEL
        images = [base64.b64encode(data).decode("ascii") for data in frame_bytes]

    runs = []
    for number in range(1, args.runs + 1):
        started = perf_counter()
        if args.backend == "qwen":
            answer = model.answer_video_frames(frames, prompt, max_new_tokens=MAX_NEW_TOKENS).strip()
            details = {}
        else:
            keep_alive = 0 if number == args.runs else "5m"
            answer, details = ollama_generate(model_name, prompt, images, keep_alive)
        elapsed = perf_counter() - started
        if not answer:
            raise ValueError(f"{args.backend} returned an empty answer.")
        print(f"Run {number} ({elapsed:.2f} s)\n{answer}", flush=True)
        runs.append({"run": number, "seconds": round(elapsed, 3), "answer": answer, **details})

    return {
        "backend": args.backend,
        "model": model_name,
        "model_initialization_seconds": init_seconds,
        "prompt": prompt,
        "frames": [
            {**frame, "sha256": hashlib.sha256(data).hexdigest()}
            for frame, data in zip(frames, frame_bytes, strict=True)
        ],
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("qwen", "gemma"), required=True)
    parser.add_argument("--frames-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=CASES, default="yellow-ball-dog",
                        help="Preset question and source frame IDs.")
    parser.add_argument("--frame-ids", type=int, nargs="+",
                        help="Override the preset with source indices in increasing order.")
    parser.add_argument("--question", help="Override the preset question.")
    parser.add_argument("--fps", type=float, default=30000 / 1001)
    parser.add_argument("--extension", default="jpg", choices=("jpg", "jpeg", "png", "webp"))
    parser.add_argument("--runs", type=int, default=2, help="Repeat to measure warm latency.")
    parser.add_argument("--model", help="Override the selected backend's default model.")
    args = parser.parse_args()

    if args.frame_ids and (args.frame_ids[0] < 0 or sorted(set(args.frame_ids)) != args.frame_ids):
        parser.error("--frame-ids must be unique, nonnegative, and increasing.")
    if not 0 < args.fps < float("inf") or args.runs < 1:
        parser.error("--fps must be positive and finite and --runs must be at least 1.")
    preset_frames, preset_question = CASES[args.case]
    args.frame_ids = args.frame_ids or preset_frames
    if args.question is None:
        args.question = preset_question
    if not args.question.strip():
        parser.error("--question cannot be empty.")
    if args.output.exists():
        parser.error("Choose a new JSON output path.")

    try:
        report = run(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Comparison failed: {exc}\n")


if __name__ == "__main__":
    main()
