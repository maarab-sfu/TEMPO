# TEMPO / VideoMind — understand long videos: people, scenes and objects

Ask about a long video the way you would ask someone who watched it:

> *What does the woman in the blue top and green trousers do in the first 5 minutes?*
> *What happens after 20:00?* · *Summarize the video.*
> *Who took the laptop that was left on the table?*

Each video is indexed **once, at upload**, into a **video memory**: every person is tracked and
described, every scene is captioned, and each minute is summarised. Questions are then routed
automatically: person questions find the described person and tell their story with timestamps and
evidence frames; scene questions use the notes and retrieved frames; object questions go to the
object-history pipeline (who left it, who took it).

## How it works

### 1. The video memory (`src/video_memory/build.py`), built once per video

| Stage | What it does | Bus video, 30 min, RTX 5060 Ti |
|---|---|---|
| scan | SAM 3.1 finds every person once per second (672 px input; frames kept at 640 px) | 3.8 min |
| people | Links detections into tracks (Hungarian matching on predicted position, size and clothing colour; then joins tracklets split by occlusion). Keeps 3 views per person and measures upper/lower clothing colours | 0.4 min |
| clip | CLIP embeddings of the person crops and of every stored frame | 0.3 min |
| describe | Qwen2.5-VL-3B describes each person (gender, age, hair, clothes, what they carry), batched | 2.8 min |
| scenes | Qwen2.5-VL-3B captions one frame every 10 s | 1.5 min |
| summary | Per-minute summaries and a whole-video summary written from the notes above | 2.0 min |

Total: 10.7 minutes for a 30-minute video (505 people tracked, 181 scene notes). Every stage is cached,
so an interrupted build resumes.

### 2. Answering (`src/video_memory/ask.py`)

The question's **time range** ("first 5 minutes", "between 2:00 and 4:30", "after 10 minutes",
"at 12:30", "at the end") restricts the search. The **route** is chosen from the wording:

| Route | Example | How it is answered |
|---|---|---|
| person | "What does the guy in the grey hoodie do?" | 1. Score every person in the time range by measured clothing colours, words in their description and CLIP. 2. Check the 16 best twice: SAM 3.1 must detect the phrase *on that person* (not a neighbour), and Qwen must answer "yes" to "Is this a ⟨description⟩?" (probability from its logits). 3. Join track fragments of the same person (strong match, similar clothes, never in two places at once). 4. Tell the story: for each stretch, how the person moved (from the track geometry) plus a Qwen caption of a crop around them; Qwen writes a short answer from that timeline only. Other candidates are offered ("Not this person?"). |
| scene | "What happens in the last 3 minutes?" | Summaries and captions of the window; for specific questions, CLIP-retrieved frames plus nearby notes go to Qwen. |
| object | "Who took the bag?" | The object-history pipeline below. |

### 3. Object history (`src/object_history/`)

| Stage | Module | What it does |
|---|---|---|
| 1. Scan | `scan.py` | Samples the video once per second. SAM 3.1 detects the object phrase and people. Cached per video and phrase, resumable. |
| 2. Resting places | `stays.py` | Clusters detections into places and labels when the object is there, with arrival and departure intervals. |
| 3. Hand-overs | `handoff.py` | Decodes ~6 fps around each arrival/departure, tracks the object from where it rests, finds who covered the place at the change and carried the object away, and follows that person until they leave the view. |
| 4. Answer | `report.py`, `pipeline.py` | Picks the object the question is about, compares placer/taker clothing, writes the answer with a timeline and evidence images. |

If people hide the place while the object leaves, the answer says the change was not observed
instead of naming whoever walked by.

## Setup

Windows 11 / Linux, Python 3.12, NVIDIA GPU (tested on an RTX 5060 Ti 16 GB; SAM 3.1 + Qwen2.5-VL-3B +
CLIP use about 10 GB).

```bash
python -m venv .venv
.venv/Scripts/activate            # Linux: source .venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

Models:

- **SAM 3.1**: put `sam3.1_multiplex.pt` (3.5 GB, from Meta's SAM 3 release, gated on Hugging Face) in `models/`.
- **Qwen2.5-VL-3B-Instruct** and **CLIP ViT-B/32** download from Hugging Face on first use.
  Both are public, so no login is needed and a stored (possibly expired) Hugging Face token is
  not sent. Once they are cached, `HF_HUB_OFFLINE=1` skips the Hub entirely (the CLI scripts do
  this by default).

## Use it

**Web app**

```bash
uvicorn src.api.main:app --port 8000
```

Open http://localhost:8000 and upload a video. After the frame index, the video memory is built in the
background (progress is shown under **Smart answers**). Videos uploaded earlier show an
**Index it now** button. With **Smart answers** ticked (the default), just ask; the answer names the
route it used, the evidence panel shows a clickable timeline with frames, and person answers offer
the other candidates.

API:

| Endpoint | Purpose |
|---|---|
| `POST /api/videos/{id}/ask` `{"question": "...", "person_id": null}` | Start an answer job (builds the memory first if needed) → `job_id` |
| `GET /api/ask/jobs/{job_id}` | Status, progress and the result |
| `GET /api/ask/jobs/{job_id}/files/{name}` | Evidence images |
| `GET` / `POST /api/videos/{id}/memory` | Memory status (people, scenes, summary) / start building it |
| `POST /api/videos/{id}/object-history` | Object history directly (see `src/api/object_history.py`) |

**Command line**

```bash
python scripts/build_video_memory.py lobby.mp4
python scripts/ask_video.py lobby.mp4 "What does the woman in blue do in the first 5 minutes?"
python scripts/ask_video.py lobby.mp4 "What does this person do?" --person 86
python scripts/ask_video.py lobby.mp4 "Who took the laptop?"
python scripts/object_history.py lobby.mp4 --object laptop --select 812,0.41,0.62,0.47,0.70
```

## Evaluation

### MEVA: people and their actions

[MEVA](https://mevadata.org) (Kitware/IARPA, CC BY 4.0) is real surveillance video with annotated
people and activities. All numbers below are for the 30-minute bus-station video (camera G331,
`python scripts/fetch_meva_demo.py`), with `python scripts/eval_video_memory.py`.

**Described-person questions** (`data/benchmarks/video_memory_meva.json`): the person followed must
match boxes of the asked-about person (46 hand-checked boxes for the woman in blue; MEVA's annotated
track for the others).

| Question (time range) | Right person | Ground truth covered | Fragments right / wrong |
|---|---|---|---|
| female in blue top and green bottom (first 5 min) | ✓ | 39% | 7 / 0 |
| woman wearing blue (first 5 min) | ✓ | 43% | 6 / 0 |
| blonde woman in the blue jacket (first 5 min) | ✓ | 59% | 8 / 0 |
| older woman with grey hair in a blue jacket | ✗ (a lookalike leads) | 75% | 4 / 2 |
| man in the black t-shirt with sunglasses on his head | ✗ | 0% | 0 / 1 |
| man in the black jacket reading a newspaper | ✓ | 100% | 1 / 0 |
| person in the grey hoodie sitting by the window | ✓ | 100% | 1 / 0 |
| person in black with red and white striped track pants | ✓ | 100% | 1 / 0 |
| man in the blue shirt with a backpack | ✓ | 100% | 1 / 0 |

Example answer to the first question: *"…is first seen standing near the ATM machine, holding an
object in her hand. She remains stationary for a few moments before being lost from view. Later,
she is seen again standing near the ATM machine…"*

**Annotated activities** (8 per type, 62 actor-activities): is the annotated person tracked at that
moment, does the memory's track summary show the event, and does the story told about that person
name the action? The same story told about a random other person in the same window is the control.

| Activity | Tracked | Event in the facts | Story names it | Control |
|---|---|---|---|---|
| sits down | 88% | 100% | 86% | 43% |
| reads a document | 100% | – | 88% | 12% |
| texts on phone | 100% | – | 75% | 25% |
| talks on phone | 100% | – | 50% | 33% |
| talks to a person | 100% | – | 25% | 0% |
| stands up | 100% | 75% | 0% | 0% |
| exits through a door | 75% | 67% | 0% | 0% |
| enters through a door | 50% | 50% | 0% | 0% |
| **all** | **89%** | **76%** | **44%** | **15%** |

Reading: the memory tracks most people and knows where they stop; captions name states seen in one
frame (sitting, reading, on the phone) well above chance, but not transitions (standing up, entering).

### Video-MME (public long-video benchmark)

[Video-MME](https://video-mme.github.io) (Fu et al., CVPR 2025) asks four-option questions about
YouTube videos; its *long* split has 300 videos of 30–60 minutes. A small subset was run: 6 long videos
(one per domain: knowledge, film, sports, art performance, life record, multilingual; 34–44 minutes
each), 18 questions, no subtitles.

```bash
python scripts/fetch_videomme.py --count 6   # reads only the chosen videos out of the 5 GB zips
python scripts/eval_videomme.py
```

Both methods use the same Qwen2.5-VL-3B:

| Method | What the model sees | Accuracy (18 questions) |
|---|---|---|
| baseline | 16 frames spread evenly over the video | 33% (6) |
| video memory | the video summary, the per-minute notes and 8 frames retrieved by CLIP for the question | 44% (8) |

Chance is 25%. The memory answered 4 questions the baseline missed and missed 2 it got; with 18
questions this is not a significant difference (exact McNemar p = 0.69), so read it as "no worse,
possibly better", not as a measured gain. Indexing took 11–17 minutes per video (0.36× real time).
For reference, the Qwen2.5-VL technical report (https://arxiv.org/abs/2502.13923) gives Qwen2.5-VL-3B
61.5% on all of Video-MME without subtitles, reading up to 768 frames per video; this subset uses the
long split only and far fewer frames, so the numbers are not comparable.

### MEVA: object history

```bash
python scripts/eval_object_history.py    # cases in data/benchmarks/object_history_meva.json
```

| Case | Question | Object found | Placer | Taker | Same/different person |
|---|---|---|---|---|---|
| owner-picks-up | Who picked up the bag at 2:28? | ✓ | ✓ | ✓ | ✓ same |
| theft-1 | Who stole the bag at 6:55? | ✓ | ✓ | ✓ (leaves right, 7:02) | ✓ different |
| theft-2 | Who took the bag from the bench at 23:31? | ✓ | ✓ | ✓ (leaves right, 23:38) | ✓ not same |
| theft-2-owner | Who left the bag at 22:33 and what happened to it? | ✓ | ✓ | ✓ | ✓ not same |
| abandoned | Who left this bag at 28:09? Is it still there? | ✓ (still there at end) | ✓ (leaves right, 28:13) | – | – |

"Placer/Taker ✓" means the person named overlaps the annotated actor at the evidence time. These
small case sets are sanity checks, not benchmark scores.

## Limitations

- **One person, many tracks.** Occlusion splits people into fragments; joining them relies on
  clothing colour and the description match, so a story can miss stretches (39–59% coverage for the
  woman in blue) or include a lookalike.
- **Small people.** Qwen2.5-VL-3B sees people that are ~100 px tall; it sometimes gets gender or
  details wrong (it called the woman in blue "male" twice), and per-frame captions miss actions
  that are transitions (standing up, entering).
- **Summaries** come from a 3B model and stay generic for long videos.
- **Fixed cameras** suit the object-history and movement reasoning; edited videos (cuts) only get
  the caption- and frame-based answers.
- Identity across time uses appearance only; there is no face recognition.
- The GPU is used by one job at a time; questions wait while a video is being indexed.

## Tests

```bash
python -m unittest discover -s tests
```

`tests/test_video_memory.py` builds a memory and answers person, scene and object questions on a
synthetic video (also through the API), and `tests/test_object_history.py` runs the object-history
pipeline; stand-ins replace SAM 3.1, Qwen and CLIP, so no GPU is needed.

## References

- MEVA: Corona et al., *MEVA: A Large-Scale Multiview, Multimodal Video Dataset for Activity Detection*, WACV 2021. https://mevadata.org
- Video-MME: Fu et al., *Video-MME: The First-Ever Comprehensive Evaluation Benchmark of Multi-modal LLMs in Video Analysis*, CVPR 2025. https://video-mme.github.io, data: https://huggingface.co/datasets/lmms-lab/Video-MME
- SAM 3: Meta AI, *SAM 3: Segment Anything with Concepts*, 2025. https://github.com/facebookresearch/sam3, run through [muggled_sam](https://github.com/heyoeyo/muggled_sam)
- Qwen2.5-VL: Bai et al., *Qwen2.5-VL Technical Report*, 2025. https://arxiv.org/abs/2502.13923, model: https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct
- CLIP: Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021. https://huggingface.co/openai/clip-vit-base-patch32
