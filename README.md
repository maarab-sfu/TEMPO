# TEMPO — understand long videos: people, scenes and objects

**[Try the recorded demo](https://maarab-sfu.github.io/projects/tempo/demo/)** · [Report](docs/report.pdf)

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
| scan | SAM 3.1 [[1]](#ref-1) finds every person once per second (672 px input; frames kept at 640 px) | 3.8 min |
| people | Fingerprints every detection with a person re-identification network (OSNet-AIN [[2]](#ref-2) [[3]](#ref-3)), links detections into tracks that stop at every doubt, then decides **who is who** (`identity.py`) from three kinds of evidence: the fingerprint; 16 yes/no details that Qwen2.5-VL checks on each track (`looks.py`: man or woman, short sleeves, cap, beanie, headphones, hood, long hair, beard …), which count only in doubtful cases; and time and place (nobody is in two places at once). Keeps 3 views per track and measures clothing colours | 2.7 min + fingerprints |
| clip | CLIP [[5]](#ref-5) embeddings of the person crops and of every stored frame | 0.3 min |
| describe | Qwen2.5-VL-3B [[4]](#ref-4) describes each track (gender, age, hair, clothes, what they carry), batched | 3.3 min |
| scenes | Qwen2.5-VL-3B captions one frame every 10 s | 1.5 min |
| summary | Per-minute summaries and a whole-video summary written from the notes above | 2.0 min |

Short actions are recognised when a question is asked, not here: see below.

About 13 minutes plus fingerprinting for a 30-minute video (121 people in 694 tracks, 181 scene notes). Every stage is cached,
so an interrupted build resumes.

### 2. Answering (`src/video_memory/ask.py`)

The question's **time range** ("first 5 minutes", "between 2:00 and 4:30", "after 10 minutes",
"at 12:30", "at the end") restricts the search. The **route** is chosen from the wording:

| Route | Example | How it is answered |
|---|---|---|
| person | "What does the guy in the grey hoodie do?" | 1. Score every person in the time range by measured clothing colours, words in their description and CLIP. 2. Check the 12 best twice, on views from up to three of their tracks: SAM 3.1 must detect the phrase *on that person* (not a neighbour), and Qwen must answer "yes" to "Is this a ⟨description⟩?" (probability from its logits). 3. Tell the story of all their tracks: for each phase (standing, sitting, walking), how the person moved (from the track geometry) plus a Qwen caption of a crop around them. Qwen also checks "Is this person sitting down?" every few seconds, and every second around a change, which times when they sit down and get up; Qwen writes a short answer from that timeline only, followed by the exact first and last sighting. Other people are offered in case the wrong one was picked. A question that fits many people ("what does this guy do?") is answered with "Which person do you mean?" and photos to click; "he" and "she" mean the person talked about before, if there is one. Questions with "when" or "timestamps" get the timeline itself instead of Qwen's retelling. Questions about being in view (when somebody comes, leaves or returns, how often, how long, "is he there at 12:30?") are answered by a program from the tracked times (`presence.py`), not by Qwen. |
| scene | "What happens in the last 3 minutes?" | Summaries and captions of the window; for specific questions, CLIP-retrieved frames plus nearby notes go to Qwen. |
| object | "Who took the bag?" | The object-history pipeline below. |

**Short actions** (`src/video_memory/actions.py`). The rest of the memory looks once per second, but putting a bag down takes
about half a second. So for person questions, V-JEPA 2 [[17]](#ref-17), already taught hand actions [[18]](#ref-18), looks at close-ups of that person (16 pictures over
2 s). It was fine-tuned here on ten MEVA actions. Asked about a moment ("what does he do at 1:48?"), TEMPO names the most
likely of the ten. Unasked, it only reports sitting down, standing up, reading, using a phone and talking to somebody:
picking up, putting down and using a door gave too many false alarms. This part is optional and needs weights you train
yourself (below); without them TEMPO answers as before.

### 3. Object history (`src/object_history/`)

| Stage | Module | What it does |
|---|---|---|
| 1. Scan | `scan.py` | Samples the video once per second. SAM 3.1 detects the object phrase and people. Cached per video and phrase, resumable. |
| 2. Resting places | `stays.py` | Clusters detections into places and labels when the object is there, with arrival and departure intervals. |
| 3. Hand-overs | `handoff.py` | Decodes ~6 fps around each arrival/departure, tracks the object from where it rests, finds who covered the place at the change and carried the object away, and follows that person until they leave the view. |
| 4. Answer | `report.py`, `pipeline.py` | Picks the object the question is about, compares placer/taker clothing, writes the answer with a timeline and evidence images. |

If people hide the place while the object leaves, the answer says the change was not observed
instead of naming whoever walked by.

The web app also has an older **Object-aware mode**: Grounding DINO [[6]](#ref-6) finds the named
object and SAM 2.1 [[7]](#ref-7) follows it.

## Setup

Windows 11 / Linux, Python 3.12, NVIDIA GPU (tested on an RTX 5060 Ti 16 GB; SAM 3.1 + Qwen2.5-VL-3B +
CLIP use about 10 GB).

```bash
python -m venv .venv
.venv/Scripts/activate            # Linux: source .venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
pip install --no-deps -r requirements-sam3.txt
```

Models:

- **SAM 3.1**: put `sam3.1_multiplex.pt` (3.5 GB, from Meta's SAM 3 release, gated on Hugging Face) in `models/`.
- **Qwen2.5-VL-3B-Instruct**, **CLIP ViT-B/32** and **OSNet-AIN** (17 MB, MIT licence) download from
  Hugging Face on first use. All are public, so no login is needed and a stored (possibly expired) Hugging Face token is
  not sent. Once they are cached, `HF_HUB_OFFLINE=1` skips the Hub entirely (the CLI scripts do
  this by default).
- **Action recogniser** (optional): `models/actions.safetensors` (200 MB) is not in this repository, because GitHub does not
  take files that large. Train it in about 95 minutes, after preparing the data (see "Short actions" under Evaluation). Its base
  model, V-JEPA 2 ViT-L (1.5 GB, MIT licence), downloads on first use.

### Docker

On Linux, or on Windows with Docker Desktop (WSL 2), with an NVIDIA driver and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
(Docker Desktop includes it):

```bash
# put sam3.1_multiplex.pt in models/ first, see above
docker compose up --build      # then open http://localhost:8000
```

The other models (about 8 GB) download on first use and are kept in a volume, as are videos and their memories. The app has
no login, so `compose.yaml` makes it reachable from this computer only. Every push builds the image and runs the
tests in it ([workflow](.github/workflows/tests.yml)), with the CPU version of PyTorch because GitHub's machines have no GPU.
The GPU version was tested by hand on Windows 11 with Docker Desktop and an RTX 5060 Ti: upload, video memory,
and questions about people, objects and short actions. Memory use peaked at 6.2 GB of the 7.5 GB that Docker gets on a PC with 16 GB
of RAM, in a test with a 3.5-minute video.

## Use it

**Web app**

```bash
uvicorn src.api.main:app --port 8000
```

Open http://localhost:8000 and upload a video. After the frame index, the video memory is built in the
background (progress is shown under **Smart answers**). Videos uploaded earlier show an
**Index it now** button. With **Smart answers** ticked (the default), just ask; the answer names the
route it used, the evidence panel shows a clickable timeline with frames. Under a person answer are
photos of other people: click one only if the answer is about the wrong person. Memories from an
older version are rebuilt on first use (a few minutes; the slow scan is reused).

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

Questions about something visible ("what is in the kid's hands?", "is she wearing shoes?") are answered by
looking for it: up to 48 moments of that person are ranked by how clearly they show the answer, and the best
ones are read together. Questions about coming, going and staying use the tracked timeline. If the best match
lacks something you asked for ("black cap"), the answer says so.

"When does he leave?", "does she come back?" and "how many times is he in view?" get an exact sentence first, then one
line per visit. It says "left" only if the person was seen at the edge of the picture or one step from it, and otherwise "I lost
sight of them". A short gap after which the person is in the same place counts as hidden, not as leaving.

## Evaluation

### Full experiment on public test data

Report: [docs/report.md](docs/report.md) ([PDF](docs/report.pdf)). Rules, with every later change dated:
[docs/evaluation_protocol.md](docs/evaluation_protocol.md).

**Who is who**, official CHIRLA [[10]](#ref-10) test set (8 recordings, 56 videos), scored with TrackEval
[[11]](#ref-11) [[12]](#ref-12) [[13]](#ref-13):

| Method | IDF1 | HOTA | MOTA |
|---|---|---|---|
| This system, first test | 68.7 | 57.9 | 59.3 |
| This system now: visual details only in doubtful cases | 70.4 | 58.8 | 59.7 |
| without visual details | 72.2 | 59.6 | 59.7 |
| without joining pieces | 44.6 | 44.5 | 54.2 |
| BoT-SORT [[14]](#ref-14) with YOLO11x [[15]](#ref-15) | 48.7 | 55.6 | 81.2 |
| BoT-SORT with YOLO11n, best published result [[10]](#ref-10) | 42.5 | – | 68.8 |

This system sees the whole video before deciding, the trackers decide frame by frame, and the detectors differ. The
second row is a follow-up prompted by the first test, so it is not an independent result (report, section 5.4).

**Questions**, with answers computed from the labels: 269 on CHIRLA (who leaves, returns, how often, same person) and
64 on MEVA [[8]](#ref-8) (short actions in 30-minute videos). The 7B model runs in 4 bits [[16]](#ref-16).

| Method | CHIRLA (chance 31%) | MEVA (chance 26%) |
|---|---|---|
| Memory, read by Qwen2.5-VL-3B | 46.1% (now 47.2%) | 31.2% |
| Memory, read by a program | 51.7% (now 52.4%) | – |
| Qwen2.5-VL-3B, 32 frames retrieved by CLIP | 37.9% | 26.6% |
| Qwen2.5-VL-3B, 32 even frames | 36.8% | 29.7% |
| Qwen2.5-VL-7B, 32 even frames | 33.8% | 29.7% |
| Question only | 34.6% | 32.8% |

The memory helps with leaving and returning (9.3 points over even frames, 95% interval 1.1 to 19.4). It did not help
with short actions, which led to the recogniser below. The visual details cost 3.5 IDF1 points; using them only in doubtful cases wins back about half and
still gives fewer people somebody else's identity than leaving them out.

```bash
pip install ultralytics bitsandbytes git+https://github.com/JonathonLuiten/TrackEval.git
python scripts/fetch_chirla.py                 # accept the CHIRLA terms on Hugging Face first; 9 GB
python scripts/eval_chirla.py run
python scripts/eval_chirla_botsort.py --detector yolo11n
python scripts/eval_chirla_botsort.py --detector yolo11x
python scripts/eval_chirla.py score
python scripts/fetch_meva_test.py
python scripts/eval_questions.py run --split test --methods blind uniform clip near notes lookup \
    notes:no_details notes:no_joining notes:botsort_yolo11x uniform7b notes:doubtful lookup:doubtful
python scripts/eval_questions.py score --split test
python scripts/make_report.py                  # figures and PDF; needs matplotlib, mistune and Chrome or Edge
```

### Short actions

Which of four actions does the marked person do at this moment? Six MEVA cameras that were used neither for training nor
for any choice, one run, accuracy averaged over the actions (chance 25%; report, section 5.5):

| Method | Main test (90 questions) | Small people, 60 to 80 px (73) |
|---|---|---|
| **TEMPO now, with the recogniser** | **92.5%** | **98.4%** |
| Qwen2.5-VL-3B with the same close-up | 62.9% | 57.1% |
| TEMPO before | 54.2% | 33.9% |
| Qwen2.5-VL-3B, 32 frames around the moment | 42.8% | 38.0% |
| Question only | 34.4% | 28.2% |

The gain over TEMPO before is 38 points (95% interval 32 to 84), but 64 of the 90 questions come from one camera. Without
options, the first choice among all ten actions is right in 79% and 85%. Reported unasked: reading 68% right and 93%
found, sitting down 75% and 50%, standing up 62% and 57%, using a phone 95% and 19%, talking to somebody 51% and 3%.

```bash
python scripts/make_action_clips.py --split train    # downloads and cuts 150 clips, keeps about 10 GB
python scripts/make_action_clips.py --split val
python scripts/train_actions.py                      # -> models/actions.safetensors; goes on after a crash
python scripts/fetch_meva_test.py --actions
python scripts/eval_questions.py run --split actions --methods blind near notes closeup actions
python scripts/eval_questions.py score --split actions          # the same with --split actions_small
python scripts/eval_action_moment.py --split actions
python scripts/eval_action_timeline.py look --split actions
python scripts/eval_action_timeline.py score --split actions
```

### Who is who

39 people in the MEVA bus video below were labelled from photo sheets by the AI assistant, not by a person (`data/benchmarks/identity_meva.json`). Every
person counts the same, so a ten-second passer-by matters as much as somebody who sits there all day:
`python scripts/eval_identity.py outputs/video_memory/<memory folder>`.

| | Fingerprint only (before) | With details, always | With details, when in doubt (now) |
|---|---|---|---|
| People mixed with somebody else | 10 of 39 | 0 of 39 | **0 of 39** |
| Share of a person's sightings under one identity | 86% | 88% | **91%** |
| Sightings tracked | 95% | 99.9% | 99.9% |
| Identities per person (1 is ideal) | 1.8 | 1.9 | **1.7** |

The settings were chosen on this video, so expect some mistakes elsewhere. Looking through all 121 identities
of the middle version also showed two small mixes among half-hidden people who are not in the labels.

### MEVA: people and their actions

[MEVA](https://mevadata.org) [[8]](#ref-8) (Kitware/IARPA, CC BY 4.0) is real surveillance video with annotated
people and activities. All numbers below are for the 30-minute bus-station video (camera G331,
`python scripts/fetch_meva_demo.py`), with `python scripts/eval_video_memory.py`.

**Described-person questions** (`data/benchmarks/video_memory_meva.json`): the person followed must
match boxes of the asked-about person (hand-checked boxes for the woman in blue and the man in the cap;
MEVA's annotated track for the others). *Before* is the version that matched people by clothing colour.

| Question (time range) | Right person | Ground truth covered: before → now |
|---|---|---|
| female in blue top and green bottom (first 5 min) | ✓ | 39% → 96% |
| woman wearing blue (first 5 min) | ✓ | 43% → 96% |
| blonde woman in the blue jacket (first 5 min) | ✓ | 59% → 96% |
| older woman with grey hair in a blue jacket | ✓ | 75%, mixed with a lookalike → 98% |
| man in the black t-shirt with sunglasses on his head | ✗ | 0% → 0% |
| man in the black jacket reading a newspaper | ✓ | 100% → 100% |
| person in the grey hoodie sitting by the window | ✓ | 100% → 94% |
| person in black with red and white striped track pants | ✓ | 100% → 100% |
| man in the blue shirt with a backpack | ✓ | 100% → 100% |
| man in the black jacket, black cap and blue jeans (whole video) | ✓ | 44%, mixed with two others → 100% |

The thresholds were set on this same video, so expect less on other footage. The boxes for the man in the
cap come from the tracker and were checked by eye; moments the detector missed are not counted.

Example answer to the first question: *"…is first seen standing near the ATM machine, holding an
object in her hand. She remains stationary for a few moments before being lost from view. Later,
she is seen again standing near the ATM machine…"*

**Annotated activities** (8 per type, 62 actor-activities): is the annotated person tracked at that
moment, does the memory's track summary show the event, and does the story told about that person
name the action? The same story told about a random other person in the same window is the control.

| Activity | Tracked | Event in the facts | Story names it | Control |
|---|---|---|---|---|
| sits down | 75% | 83% | 83% | 50% |
| reads a document | 100% | – | 100% | 0% |
| texts on phone | 100% | – | 88% | 50% |
| talks on phone | 83% | – | 100% | 60% |
| talks to a person | 88% | – | 29% | 29% |
| stands up | 100% | 88% | 50% | 12% |
| exits through a door | 62% | 100% | 0% | 0% |
| enters through a door | 88% | 100% | 0% | 14% |
| **all** | **87%** | **92%** | **57%** | **26%** |

(Previous version: 89%, 80%, 44%, 7%. Stories now look at more moments, so they name more actions, but the
control rises too: the lead over it is 31 points, against 37 before.)

Reading: the memory tracks most people and knows where they stop; stories name states
(sitting, reading, on the phone) above chance, and standing up half the time; talking to somebody and using a
door are not named better than chance.

### Video-MME (public long-video benchmark)

[Video-MME](https://video-mme.github.io) [[9]](#ref-9) (Fu et al., CVPR 2025) asks four-option questions about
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
For reference, the Qwen2.5-VL technical report [[4]](#ref-4) gives Qwen2.5-VL-3B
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

- **Who is who** relies on whole-body appearance and visible details, tuned on little footage. On CHIRLA a third of returning people were not tracked after their return. When in doubt it
  splits: one person can appear as two or three entries. People seen only as a sliver can still be confused;
  somebody who changes clothes becomes a new person.
- **Small people.** Qwen2.5-VL-3B sees people that are ~100 px tall; it sometimes gets gender or
  details wrong (it called the woman in blue "male" twice).
- **Actions nobody asks about.** The recogniser knows ten actions from MEVA's surveillance videos. Unasked, it misses most phone
  use and conversations, and does not report picking up, putting down or doors. Asked about a moment when none of
  the ten happens, it may still name one.
- **Short actions make person answers slower**, by up to 40 s for somebody who is in view for long.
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

Models:

1. <a id="ref-1"></a>**SAM 3.** Meta AI, *SAM 3: Segment Anything with Concepts*, 2025. [arXiv:2511.16719](https://arxiv.org/abs/2511.16719), [code](https://github.com/facebookresearch/sam3). This project runs the newer SAM 3.1 weights through [muggled_sam](https://github.com/heyoeyo/muggled_sam).
2. <a id="ref-2"></a>**OSNet.** Zhou et al., *Omni-Scale Feature Learning for Person Re-Identification*, ICCV 2019. [arXiv:1905.00953](https://arxiv.org/abs/1905.00953)
3. <a id="ref-3"></a>**OSNet-AIN.** Zhou et al., *Learning Generalisable Omni-Scale Representations for Person Re-Identification*, TPAMI 2021. [arXiv:1910.06827](https://arxiv.org/abs/1910.06827), [weights](https://huggingface.co/kaiyangzhou/osnet)
4. <a id="ref-4"></a>**Qwen2.5-VL.** Bai et al., *Qwen2.5-VL Technical Report*, 2025. [arXiv:2502.13923](https://arxiv.org/abs/2502.13923), [model](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)
5. <a id="ref-5"></a>**CLIP.** Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020), [model](https://huggingface.co/openai/clip-vit-base-patch32)
6. <a id="ref-6"></a>**Grounding DINO.** Liu et al., *Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection*, ECCV 2024. [arXiv:2303.05499](https://arxiv.org/abs/2303.05499), [model](https://huggingface.co/IDEA-Research/grounding-dino-tiny)
7. <a id="ref-7"></a>**SAM 2.** Ravi et al., *SAM 2: Segment Anything in Images and Videos*, 2024. [arXiv:2408.00714](https://arxiv.org/abs/2408.00714), [code](https://github.com/facebookresearch/sam2)

Evaluation data:

8. <a id="ref-8"></a>**MEVA.** Corona et al., *MEVA: A Large-Scale Multiview, Multimodal Video Dataset for Activity Detection*, WACV 2021. [arXiv:2012.00914](https://arxiv.org/abs/2012.00914), [data](https://mevadata.org)
9. <a id="ref-9"></a>**Video-MME.** Fu et al., *Video-MME: The First-Ever Comprehensive Evaluation Benchmark of Multi-modal LLMs in Video Analysis*, CVPR 2025. [arXiv:2405.21075](https://arxiv.org/abs/2405.21075), [project](https://video-mme.github.io), [data](https://huggingface.co/datasets/lmms-lab/Video-MME)
10. <a id="ref-10"></a>**CHIRLA.** Dominguez-Dager et al., *CHIRLA: Comprehensive High-resolution Identification and Re-identification for Large-scale Analysis*, 2025. [arXiv:2502.06681](https://arxiv.org/abs/2502.06681)
11. <a id="ref-11"></a>**TrackEval.** Luiten and Hoffhues, 2020. [code](https://github.com/JonathonLuiten/TrackEval)
12. <a id="ref-12"></a>**HOTA.** Luiten et al., *HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking*, IJCV 2020. [arXiv:2009.07736](https://arxiv.org/abs/2009.07736)
13. <a id="ref-13"></a>**IDF1.** Ristani et al., *Performance Measures and a Data Set for Multi-Target, Multi-Camera Tracking*, ECCV Workshops 2016. [arXiv:1609.01775](https://arxiv.org/abs/1609.01775)

Compared methods:

14. <a id="ref-14"></a>**BoT-SORT.** Aharon et al., *BoT-SORT: Robust Associations Multi-Pedestrian Tracking*, 2022. [arXiv:2206.14651](https://arxiv.org/abs/2206.14651)
15. <a id="ref-15"></a>**YOLO11.** Jocher and Qiu, *Ultralytics YOLO11*, 2024. [code](https://github.com/ultralytics/ultralytics) (AGPL-3.0, used for the comparison only)
16. <a id="ref-16"></a>**4-bit compression.** Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs*, 2023. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314); Qwen2.5-VL-7B is from [[4]](#ref-4)

Short actions:

17. <a id="ref-17"></a>**V-JEPA 2.** Assran et al., *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*, 2025. [arXiv:2506.09985](https://arxiv.org/abs/2506.09985), [model](https://huggingface.co/facebook/vjepa2-vitl-fpc16-256-ssv2)
18. <a id="ref-18"></a>**Something-Something.** Goyal et al., *The "something something" video database for learning and evaluating visual common sense*, ICCV 2017. [arXiv:1706.04261](https://arxiv.org/abs/1706.04261). The V-JEPA 2 weights used here were already taught on it by their authors
