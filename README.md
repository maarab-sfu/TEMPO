# TEMPO / VideoMind — follow objects through long videos

Ask questions about what happened to an object in a long, fixed-camera video:

> *Who left the laptop on the table, and who took it 20 minutes later?*

The **object history** pipeline finds every place the object rests, works out when it
arrived and when it left, inspects those moments frame by frame to find the person who
handled it, follows that person to where they leave the view, and answers with
timestamps and evidence images. It also ships the earlier VideoMind features: indexed
video Q&A with cited frames and a short-clip object-aware mode.

## How object history works

| Stage | Module | What it does |
|---|---|---|
| 1. Scan | `src/object_history/scan.py` | Samples the video once per second. SAM 3.1 detects the object phrase and people (masks stored run-length encoded). Cached per video + phrase, resumable. |
| 2. Resting places | `src/object_history/stays.py` | Clusters detections into places, splits each place's timeline into segments (at occlusions and appearance jumps), and labels segments "object there" by detection rate and appearance. Output: stays with arrival `[last empty, first seen]` and departure `[last seen, first empty]` intervals. |
| 3. Hand-overs | `src/object_history/handoff.py` | Decodes ~6 fps around each arrival/departure. Tracks the object from where it rests (both directions, drift-gated), classifies the place as full/empty/hidden against reference views, and scores people by covering the place at the change, carrying the object, and walking away/in. Follows the handler with the SAM 3.1 tracker until they leave the view. |
| 4. Answer | `src/object_history/report.py`, `pipeline.py` | Picks the object the question is about (intent + any time mentioned), compares placer/taker clothing colours, writes the answer, timeline and annotated evidence images; optional Qwen2.5-VL person descriptions. |

Honest failure modes are reported as such: if people hide the place while the object
leaves, the answer says the change was not observed instead of naming whoever walked by.

## Setup

Windows 11 / Linux, Python 3.12, NVIDIA GPU (tested on an RTX 5060 Ti 16 GB).

```bash
python -m venv .venv
.venv/Scripts/activate            # Linux: source .venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

Models:

- **SAM 3.1** — put `sam3.1_multiplex.pt` (3.5 GB, from Meta's SAM 3 release, gated on Hugging Face) in `models/`.
- **Qwen2.5-VL-3B-Instruct** and **CLIP ViT-B/32** download from Hugging Face on first use.
  Once cached, set `HF_HUB_OFFLINE=1` (the CLI scripts do this by default) so an expired
  Hugging Face token cannot break loading.

## Use it

**Web app**

```bash
uvicorn src.api.main:app --port 8000
```

Open http://localhost:8000, upload a video, tick **Object history (long videos)**, type the
object (e.g. `laptop`) and ask. Optionally pause the video and **Select it on the video**
to point at the exact object. The answer lists other candidate objects you can switch to,
and the evidence panel shows a clickable timeline with annotated frames.

API: `POST /api/videos/{video_id}/object-history` with
`{"object_phrase": "laptop", "question": "...", "selection": {"t": 812.0, "x1": .41, "y1": .62, "x2": .47, "y2": .70}}`
→ `job_id`; poll `GET /api/object-history/jobs/{job_id}`; evidence images at
`GET /api/object-history/jobs/{job_id}/files/{name}`.

**Command line**

```bash
python scripts/object_history.py lobby.mp4 --object laptop --question "Who took the laptop at 20:15?"
python scripts/object_history.py lobby.mp4 --object laptop --instance 3 --describe
python scripts/object_history.py lobby.mp4 --object laptop --select 812,0.41,0.62,0.47,0.70
```

Cost: the first question scans the whole video (about 0.3 s of GPU time per second of
video, so ~9 minutes for 30 minutes); later questions reuse the scan and take 40–110 s.

## Evaluation on MEVA

[MEVA](https://mevadata.org) (Kitware/IARPA, CC BY 4.0) provides real surveillance video
with annotated *put down*, *pick up*, *steal* and *abandon* activities, including the boxes
of the people involved.

```bash
python scripts/fetch_meva_demo.py        # 6 clips of camera bus.G331 -> one 30-min video + ground truth
python scripts/eval_object_history.py    # cases in data/benchmarks/object_history_meva.json
```

Result (30 minutes, a busy bus station with dozens of bags):

| Case | Question | Object found | Placer | Taker | Same/different person |
|---|---|---|---|---|---|
| owner-picks-up | Who picked up the bag at 2:28? | ✓ | ✓ | ✓ | ✓ same |
| theft-1 | Who stole the bag at 6:55? | ✓ | ✓ | ✓ (leaves right, 7:02) | ✓ different |
| theft-2 | Who took the bag from the bench at 23:31? | ✓ | ✓ | ✓ (leaves right, 23:38) | ✓ not same |
| theft-2-owner | Who left the bag at 22:33 and what happened to it? | ✓ | ✓ | ✓ | ✓ not same |
| abandoned | Who left this bag at 28:09? Is it still there? | ✓ (still there at end) | ✓ (leaves right, 28:13) | – | – |

"Placer/Taker ✓" means the person named overlaps the annotated actor at the evidence time.
Five cases are a sanity check, not a benchmark score.

## Limitations

- Fixed cameras only; the location-based reasoning breaks with a moving camera.
- Person identity across time uses clothing colour; people dressed alike are reported as
  "cannot tell". There is no face or long-term re-identification.
- A question without a time or a selected object can be ambiguous when many similar
  objects move (e.g. a bus station full of bags); the answer then lists the other candidates.
- Objects SAM 3.1 cannot detect by name need a box selection on a paused frame.

## Other components

- `src/pipeline/video_rag.py` — CLIP frame index + Qwen2.5-VL answers with cited frames (the default chat mode).
- `src/api/object_query.py` — object-aware answers for clips up to 60 s (SAM 2/3 grounding + tracking).
- `scripts/` — research and evaluation scripts (NExT-GQA, DAVIS, scene QA).

## Tests

```bash
python -m unittest discover -s tests
```

`tests/test_object_history.py` runs the whole object-history pipeline on a synthetic video
with a colour-blob stand-in for SAM 3.1, so it needs no GPU.

## References

- MEVA: Corona et al., *MEVA: A Large-Scale Multiview, Multimodal Video Dataset for Activity Detection*, WACV 2021. https://mevadata.org
- SAM 3: Meta AI, *Segment Anything with Concepts*, 2025. https://github.com/facebookresearch/sam3 — run through [muggled_sam](https://github.com/heyoeyo/muggled_sam)
- Qwen2.5-VL: https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct
- CLIP: Radford et al., 2021. https://huggingface.co/openai/clip-vit-base-patch32
