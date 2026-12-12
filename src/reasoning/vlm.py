import json
import re
import torch

from pathlib import Path
from PIL import Image

from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
)

from src.reasoning.frame_labels import FRAME_LABELS, citation_token_prefix


class VisionLanguageModel:

    def __init__(
        self,
        model_name="Qwen/Qwen2.5-VL-3B-Instruct",
    ):

        self.device = (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print(f"Loading VLM: {model_name}")
        print(f"Available device: {self.device}")

        self.processor = AutoProcessor.from_pretrained(
            model_name,
            min_pixels=256 * 28 * 28,
            max_pixels=512 * 28 * 28,
        )

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            device_map="auto",
            attn_implementation="sdpa",
        )

        self.model.eval()
        if torch.cuda.is_available():
            print(
                "GPU memory allocated:",
                round(torch.cuda.memory_allocated() / 1024**3, 2),
                "GB"
            )

        print("VLM loaded successfully")

    @torch.inference_mode()
    def answer_image(
        self,
        image_path,
        question,
        max_new_tokens=128,
    ):

        image_path = Path(image_path)

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a visual question-answering assistant. "
                    "Always respond in English. "
                    "Answer using only the visual evidence provided. "
                    "Do not assume that an event occurred merely because it seems likely. "
                    "If the evidence is insufficient, explicitly say so. "
                    "Keep answers concise."
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {
                        "type": "text",
                        "text": question,
                    },
                ],
            },
        ]

        prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.processor(
            text=[prompt],
            images=[image],
            return_tensors="pt",
        )

        # Inputs go to the model's input embedding device.
        input_device = self.model.get_input_embeddings().weight.device
        inputs = inputs.to(input_device)

        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

        # Remove prompt tokens from the output.
        generated_ids = generated_ids[
            :,
            inputs["input_ids"].shape[1]:,
        ]

        answer = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        return answer.strip()

    @torch.inference_mode()
    def answer_images_batch(self, images, question, max_new_tokens=64, system=None):
        """One question asked separately about each image, generated as one batch.

        ``images`` holds paths or PIL images. Returns one answer per image.
        """
        if not images:
            return []
        pictures = []
        for item in images:
            if isinstance(item, (str, Path)):
                with Image.open(item) as img:
                    pictures.append(img.convert("RGB"))
            else:
                pictures.append(item.convert("RGB"))
        system = system or ("You describe images. Always respond in English. Describe only what is visible. "
                            "Keep answers concise.")
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        tokenizer = self.processor.tokenizer
        side, tokenizer.padding_side = tokenizer.padding_side, "left"
        try:
            inputs = self.processor(text=[prompt] * len(pictures), images=pictures, padding=True, return_tensors="pt")
        finally:
            tokenizer.padding_side = side
        inputs = inputs.to(self.model.get_input_embeddings().weight.device)
        generated = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        generated = generated[:, inputs["input_ids"].shape[1]:]
        return [text.strip() for text in self.processor.batch_decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)]

    @torch.inference_mode()
    def yes_probability_batch(self, images, question, system=None):
        """P(answer starts with "Yes") for a yes/no question about each image, from one forward pass."""
        if not images:
            return []
        pictures = []
        for item in images:
            if isinstance(item, (str, Path)):
                with Image.open(item) as img:
                    pictures.append(img.convert("RGB"))
            else:
                pictures.append(item.convert("RGB"))
        system = system or "You check images carefully. Answer only Yes or No."
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": [{"type": "image"},
                                                 {"type": "text", "text": f"{question} Answer Yes or No."}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        tokenizer = self.processor.tokenizer
        side, tokenizer.padding_side = tokenizer.padding_side, "left"
        try:
            inputs = self.processor(text=[prompt] * len(pictures), images=pictures, padding=True, return_tensors="pt")
        finally:
            tokenizer.padding_side = side
        inputs = inputs.to(self.model.get_input_embeddings().weight.device)
        logits = self.model(**inputs, logits_to_keep=1).logits[:, -1, :].float()  # only the next word matters
        yes = [tokenizer.encode(word, add_special_tokens=False)[0] for word in ("Yes", "yes")]
        no = [tokenizer.encode(word, add_special_tokens=False)[0] for word in ("No", "no")]
        pair = torch.stack([logits[:, yes].logsumexp(-1), logits[:, no].logsumexp(-1)], dim=-1)
        return pair.softmax(-1)[:, 0].cpu().tolist()

    @torch.inference_mode()
    def yes_probabilities(self, images, questions, system=None, batch=16):
        """P("Yes") for many yes/no questions about many images: a list per image.

        Each image is read once; the questions then branch off that cached reading, so a second
        question costs a small fraction of the first. Same prompt as ``yes_probability_batch``.
        """
        system = system or "You check images carefully. Answer only Yes or No."
        tokenizer, device = self.processor.tokenizer, self.model.get_input_embeddings().weight.device
        yes = [tokenizer.encode(word, add_special_tokens=False)[0] for word in ("Yes", "yes")]
        no = [tokenizer.encode(word, add_special_tokens=False)[0] for word in ("No", "no")]
        mark = "<<question>>"
        template = self.processor.apply_chat_template(
            [{"role": "system", "content": system},
             {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": mark}]}],
            tokenize=False, add_generation_prompt=True)
        head, tail = template.split(mark)
        endings = [tokenizer.encode(f"{q} Answer Yes or No.{tail}", add_special_tokens=False) for q in questions]
        out = []
        for start in range(0, len(images), batch):
            pictures = [image.convert("RGB") for image in images[start:start + batch]]
            side, tokenizer.padding_side = tokenizer.padding_side, "left"
            try:
                inputs = self.processor(text=[head] * len(pictures), images=pictures, padding=True, return_tensors="pt")
            finally:
                tokenizer.padding_side = side
            inputs = inputs.to(device)
            mask, count = inputs["attention_mask"], inputs["input_ids"].shape[1]
            positions, _ = self.model.model.get_rope_index(inputs["input_ids"], inputs["image_grid_thw"],
                                                           attention_mask=mask)
            read = self.model(**inputs, position_ids=positions, use_cache=True, logits_to_keep=1)
            cache, after = read.past_key_values, positions.amax(dim=(0, 2)) + 1
            answers = []
            for ending in endings:
                ids = torch.tensor([ending] * len(pictures), device=device)
                steps = torch.arange(len(ending), device=device)
                logits = self.model(
                    input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1,
                    attention_mask=torch.cat([mask, torch.ones_like(ids)], dim=1),
                    position_ids=(after[:, None] + steps).expand(3, -1, -1),
                    cache_position=count + steps).logits[:, -1, :].float()
                cache.crop(count)  # forget this question, keep the image
                pair = torch.stack([logits[:, yes].logsumexp(-1), logits[:, no].logsumexp(-1)], dim=-1)
                answers.append(pair.softmax(-1)[:, 0])
            out += torch.stack(answers, dim=1).cpu().tolist()
        return out

    @torch.inference_mode()
    def answer_text(self, prompt, max_new_tokens=256, system=None):
        """Text-only generation (summaries, answers composed from notes)."""
        system = system or ("You are a careful assistant. Always respond in English. Use only the information "
                            "you are given; if it is not enough, say so.")
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": [{"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], return_tensors="pt")
        inputs = inputs.to(self.model.get_input_embeddings().weight.device)
        generated = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                        repetition_penalty=1.05)
        generated = generated[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(generated, skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)[0].strip()

    @torch.inference_mode()
    def answer_video_frames(
        self,
        frames,
        question,
        max_new_tokens=256,
        structured=False,
        attribution_answer=None,
        frame_labels=None,
    ):
        """
        Answer a question using multiple timestamped video frames.

        Args:
            frames: List of dictionaries containing:
                - image_path
                - timestamp
            question: Natural-language question.
            max_new_tokens: Maximum generated tokens.
            frame_labels: Use constrained letter citations for the chronologically ordered images.

        Returns:
            Generated answer.
        """

        if not frames:
            raise ValueError("At least one frame is required.")

        if frame_labels is not None and (
            len(frame_labels) != len(frames) or frame_labels != FRAME_LABELS[:len(frames)]
        ):
            raise ValueError("Each evidence frame needs a consecutive letter label")

        # Ensure chronological ordering.
        frames = sorted(
            frames,
            key=lambda x: x["timestamp"]
        )

        images = []
        content = []

        labels_description = ("Their timestamps are provided in seconds. " if frame_labels is None
                              else "Each image has a letter label. ")
        content.append({
            "type": "text",
            "text": (
                "The following images are sampled frames from "
                "the same video, ordered chronologically. "
                f"{labels_description}"
                "Use only the observed frames as evidence. "
                "Do not assume what happened between frames.\n"
            )
        })

        for i, frame in enumerate(frames):

            with Image.open(frame["image_path"]) as img:
                images.append(img.convert("RGB"))

            label = (f"Frame {i + 1}, timestamp {frame['timestamp']:.2f} seconds"
                     if frame_labels is None else f"Image {frame_labels[i]}")
            content.append({
                "type": "text",
                "text": f"{label}:"
            })

            content.append({
                "type": "image"
            })

        content.append({
            "type": "text",
            "text": f"Question: {question}"
        })
        if attribution_answer is not None:
            content.append({
                "type": "text",
                "text": (
                    "Attribution task only. The answer below has ALREADY been generated. "
                    "Do not answer the question again or revise the answer. "
                    f"Existing answer: {attribution_answer}\n"
                    f"Choose supporting frame numbers ONLY from {list(range(1, len(frames) + 1))}. "
                    "Return ONLY JSON with the single key cited_frames, e.g. "
                    "{\"cited_frames\": [1, 2]}. "
                    "Select frames only if they visibly support the existing answer; "
                    "otherwise return {\"cited_frames\": []}. "
                    "Do not use timestamps or indexed frame IDs as frame numbers."
                )
            })
        elif structured:
            content.append({
                "type": "text",
                "text": (
                    "Return ONLY a JSON object with keys answer and cited_frames. "
                    "cited_frames must be a list of frame numbers from the provided "
                    "Frame 1, Frame 2, etc. labels that directly support the answer. "
                    "Use [] if evidence is insufficient. Do not invent frame numbers. "
                    "For insufficient evidence, say so in answer."
                )
            })

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a video question-answering assistant. "
                    "Always answer in English. "
                    "Reason about the chronological sequence "
                    "of the provided frames. "
                    "Distinguish observed events from assumptions. "
                    "If the frames do not establish an answer, "
                    "state that the evidence is insufficient. "
                    + ("When possible, reference relevant timestamps." if frame_labels is None else "")
                )
            },
            {
                "role": "user",
                "content": content
            }
        ]

        prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.processor(
            text=[prompt],
            images=images,
            return_tensors="pt"
        )

        input_device = (
            self.model.get_input_embeddings().weight.device
        )

        inputs = inputs.to(input_device)

        print("Input token shape:", inputs["input_ids"].shape)
        print("Pixel values shape:", inputs["pixel_values"].shape)
        print("Model dtype:", self.model.dtype)
        print(
            "GPU memory allocated:",
            round(torch.cuda.memory_allocated() / 1024**3, 2),
            "GB"
        )

        generation_options = {}
        if frame_labels is not None:
            eos_ids = self.model.generation_config.eos_token_id or self.processor.tokenizer.eos_token_id
            generation_options["eos_token_id"] = eos_ids
            generation_options["prefix_allowed_tokens_fn"] = citation_token_prefix(
                self.processor.tokenizer, frame_labels, eos_ids, inputs["input_ids"].shape[1],
            )
        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.1,
            use_cache=True,
            **generation_options,
        )

        generated_ids = generated_ids[
            :,
            inputs["input_ids"].shape[1]:
        ]

        answer = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]

        return answer.strip()
    def answer_video_frames_grounded(self, frames, question):
        """Generate the answer with the original prompt, then attribute separately.

        Citations are model-selected, not independently verified support.
        """
        ordered_frames = sorted(frames, key=lambda f: f["timestamp"])
        # Stage 1 must remain identical to the M3.2 answer-generation call.
        answer = self.answer_video_frames(ordered_frames, question)
        # Stage 2 may fail, but it must never overwrite Stage 1's answer.
        raw = self.answer_video_frames(
            ordered_frames, question, max_new_tokens=128,
            attribution_answer=answer,
        )
        result = parse_attribution_response(raw, ordered_frames, answer)
        print("[M3.3] Raw attribution:", repr(raw), flush=True)
        print("[M3.3] Parsed attribution:", repr(result), flush=True)
        return result


def parse_grounded_response(raw, frames):
    """Parse model output without allowing fabricated or out-of-range citations."""
    answer = raw.strip()
    cited = []
    parsed = False
    try:
        # Allow a fenced JSON response, but do not guess citations from prose.
        candidate = answer
        if candidate.startswith("```"):
            candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate).strip()
        payload = json.loads(candidate)
        if isinstance(payload, dict) and isinstance(payload.get("answer"), str):
            answer = payload["answer"].strip()
            numbers = payload.get("cited_frames", [])
            if isinstance(numbers, list):
                parsed = True
                for number in numbers:
                    if type(number) is int and 1 <= number <= len(frames):
                        frame_id = frames[number - 1]["frame_id"]
                        if frame_id not in cited:
                            cited.append(frame_id)
    except (ValueError, TypeError, KeyError):
        pass
    return {
        "answer": answer,
        "cited_frame_ids": cited,
        "grounding_status": "cited" if cited else "unverified",
        "citation_parse_ok": parsed,
    }


def parse_attribution_response(raw, frames, answer):
    """Accept only a JSON list of in-range, 1-based supplied-frame numbers."""
    cited = []
    parsed = False
    try:
        candidate = raw.strip()
        if candidate.startswith("```"):
            candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate).strip()
        payload = json.loads(candidate)
        if isinstance(payload, dict) and isinstance(payload.get("cited_frames"), list):
            parsed = True
            for number in payload["cited_frames"]:
                if type(number) is int and 1 <= number <= len(frames):
                    frame_id = frames[number - 1]["frame_id"]
                    if frame_id not in cited:
                        cited.append(frame_id)
    except (ValueError, TypeError, KeyError):
        pass
    return {
        "answer": answer,
        "cited_frame_ids": cited,
        "grounding_status": "cited" if cited else "unverified",
        "citation_parse_ok": parsed,
    }
