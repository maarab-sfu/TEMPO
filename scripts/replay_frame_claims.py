"""Replay saved comparison frames through Qwen and TEMPO's claim verifier."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.answer_track_timeline import ground_claim, observe_window, verify_claim
from scripts.link_scene_tracklets import read_json


def read_frame_report(path):
    report = read_json(path)
    frames = report["frames"]
    if not isinstance(frames, list) or not 1 <= len(frames) <= 8:
        raise ValueError(f"{path}: expected between one and eight saved frames.")
    indices = [frame["source_frame_index"] for frame in frames]
    timestamps = [frame["timestamp"] for frame in frames]
    if indices != sorted(set(indices)) or timestamps != sorted(set(timestamps)):
        raise ValueError(f"{path}: expected unique frames in chronological order.")
    for frame in frames:
        image = Path(frame["image_path"])
        fingerprint = hashlib.sha256(image.read_bytes()).hexdigest()
        if frame["is_clean"] is not True or fingerprint != frame["sha256"]:
            raise ValueError(f"{path}: saved clean frame differs from the report: {image}")
    return report


def replay_window(model, frames, questions, negative_control):
    results = [
        {"question": question, **observe_window(model, frames, [], question, None)}
        for question in questions
    ]
    control = None
    if negative_control:
        control = verify_claim(
            model, frames, [], "Does this action occur in the supplied frames?", None,
            "change", negative_control, [], None,
        )
    return {
        "frame_indices": [frame["source_frame_index"] for frame in frames],
        "answers": results,
        "negative_control": control,
    }


def resolve_control(specification, paths, reports):
    expected, first, second, claim = specification
    if expected not in {"supported", "rejected"} or not claim.strip():
        raise ValueError("Each control needs an expected verdict (supported or rejected) and a claim.")
    first, second = int(first), int(second)
    if not 0 <= first < second:
        raise ValueError("Each control needs two distinct frame IDs in chronological order.")
    matches = []
    for path, report in zip(paths, reports, strict=True):
        frames = {
            frame["source_frame_index"]: frame for frame in report["frames"]
        }
        if first in frames and second in frames:
            matches.append((path, [frames[first], frames[second]]))
    if len(matches) != 1:
        raise ValueError(f"Control frames {first} and {second} must appear together in exactly one report.")
    path, pair = matches[0]
    return {
        "report": str(path), "frame_indices": [first, second],
        "expected": expected, "claim": claim.strip(),
    }, pair


def check_control(model, control, pair):
    evidence, raw = ground_claim(
        model, pair, control["claim"], "What action or change is visible?", 2, pair_check=True,
    )
    observed = "inconclusive"
    if evidence:
        observed = "supported"
    elif raw.strip().upper() == "NONE":
        observed = "rejected"
    else:
        try:
            verdict = json.loads(raw)
        except ValueError:
            verdict = None
        if isinstance(verdict, dict) and verdict.get("frames") == []:
            observed = "rejected"
    return {
        **control, "observed": observed, "passed": observed == control["expected"],
        "raw_attribution": raw, "evidence": evidence,
    }


def check_verdict_control(model, control, pair):
    prompt = (
        "Do these two images, in chronological order, show the proposed claim? "
        "Use only what is visible, including the named objects and direction of motion. "
        "Reply YES if the images jointly support the claim, NO if they show a conflicting "
        "action or state, or UNCLEAR if there is too little visible evidence to decide. "
        "Reply with exactly one word.\n"
        f"Proposed claim: {control['claim']}"
    )
    raw = model.answer_video_frames(pair, prompt, max_new_tokens=16)
    observed = {"YES": "supported", "NO": "rejected", "UNCLEAR": "inconclusive"}.get(
        raw.strip().rstrip(".").upper(), "invalid_response",
    )
    return {
        **control, "observed": observed, "passed": observed == control["expected"],
        "raw_verdict": raw,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="append", type=Path, required=True,
                        help="A compare_frame_qa.py JSON output. Repeat for more windows.")
    parser.add_argument("--question", action="append", default=[],
                        help="One question per generation pass. Repeat to ask multiple questions.")
    parser.add_argument("--negative-control", help="A known unsupported action to check in every window.")
    parser.add_argument("--control", action="append", nargs=4, default=[],
                        metavar=("EXPECTED", "FRAME1", "FRAME2", "CLAIM"),
                        help="Check a known claim directly on an exact pair of source frames. Repeat as needed.")
    parser.add_argument("--control-mode", choices=("citation", "verdict"), default="citation",
                        help="Use frame citations or a direct YES/NO/UNCLEAR verdict for pair controls.")
    parser.add_argument("--model", help="Override the Qwen model or cached snapshot path in the first report.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new JSON output path.")
    if not (args.question or args.negative_control or args.control):
        parser.error("Specify a question, a negative control or a frame-pair control.")
    if args.control_mode == "verdict" and not args.control:
        parser.error("Verdict mode requires at least one frame-pair control.")
    if any(not question.strip() for question in args.question):
        parser.error("Questions must be nonempty.")

    try:
        reports = [read_frame_report(path) for path in args.report]
        controls = [resolve_control(spec, args.report, reports) for spec in args.control]
        model_name = args.model or reports[0]["model"]
        from src.reasoning.vlm import VisionLanguageModel

        model = VisionLanguageModel(model_name=model_name)
        windows = [
            {"report": str(path), **replay_window(model, report["frames"], args.question, args.negative_control)}
            for path, report in zip(args.report, reports, strict=True)
        ] if args.question or args.negative_control else []
        result = {"model": model_name, "windows": windows}
        if controls:
            check = check_verdict_control if args.control_mode == "verdict" else check_control
            result["control_mode"] = args.control_mode
            result["controls"] = [check(model, control, pair) for control, pair in controls]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
            stream.write("\n")

        for window in windows:
            print(window["report"])
            for answer in window["answers"]:
                print(f"  {answer['question']} ({answer['status']})")
                for event in answer["events"]:
                    ids = ", ".join(str(frame["source_frame_index"]) for frame in event["evidence"])
                    print(f"    {event['claim']} [{ids}]")
            if window["negative_control"] is not None:
                print(f"  Negative control: {window['negative_control']['status']}")
        for control in result.get("controls", []):
            first, second = control["frame_indices"]
            raw_key = "raw_verdict" if args.control_mode == "verdict" else "raw_attribution"
            print(
                f"  Frames {first}, {second}: {control['claim']} "
                f"(expected {control['expected']}, got {control['observed']}, "
                f"raw {control[raw_key]!r})"
            )
        print(f"Report saved to {args.output}")
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"Claim replay failed: {exc}\n")


if __name__ == "__main__":
    main()
