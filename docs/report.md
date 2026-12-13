# Remembering Who Is Who: Identity Memory for Questions About People in Long Video

Mohammad Amin Arab · December 2026

**Abstract.** Small vision-language models see a few dozen frames of a long video and cannot say who came back, or when. This report tests a system that first watches the whole video, follows every person, joins their separate appearances, and stores the result as a memory that a 3-billion-parameter model reads. Everything runs on one consumer GPU. On the CHIRLA test set (8 recordings, 56 videos) it reaches 68.7 IDF1, against 48.7 for the strongest BoT-SORT run here and 42.5 for the best published result; the trackers work online and with other detectors, so this is a comparison of systems, not of linking methods alone. On 269 questions about people in the same videos, the 3B model answers 46.1% correctly with the memory and 36.8% with 32 frames (difference 9.3 points, 95% interval 1.1 to 19.4; chance 31.4%). A program that reads the same memory reaches 51.7%. On 64 questions about actions in 30-minute surveillance videos the memory gives no gain. A change made after these results, using visual details only in doubtful cases, raises IDF1 to 70.4 on the same test set. The results support identity memory for questions of presence and return, and show that recognising small actions remains unsolved here.

## 1. Introduction

Ask somebody who watched a two-hour video when a person left and whether they came back, and they will usually know. A vision-language model that receives 32 frames will usually not: the moment is likely to fall between frames, and nothing tells the model that two distant figures are the same person.

The question tested here is: **does remembering who is who let a small local model answer questions about people in long video better than the same model shown sampled or retrieved frames?**

Contributions:

- a local system that builds a per-person memory of a video, and an evaluation of its identities on a public benchmark;
- 333 multiple-choice questions whose answers are computed from public labels, so no judge model is needed;
- tests with each part of the system removed, including one part that turned out not to help.

The rules were written before the first test run. The system was improved once more after that, on development data only and before any test score was computed. Every change is dated in [the protocol](evaluation_protocol.md).

## 2. Related work

**Tracking.** BoT-SORT [2] links detections frame by frame using motion and appearance. Trackers of this kind are online and forget a person soon after they disappear. CHIRLA [1] targets the opposite case: 22 people recorded over seven months by seven cameras, who leave, return and change clothes.

**Memory and retrieval for long video.** M3-Agent [3] builds long-term memory organised around entities from images and sound, with trained models. Video-RAG [4] adds text from speech, on-screen writing and object detection to a video model's input. The system here shares the idea of an entity memory, but is limited to people seen by one camera, needs no training and uses a 3B model. Neither system was run for this report.

## 3. System

1. **Scan.** SAM 3.1 [5] finds every person once per second.
2. **Link.** A re-identification network, OSNet-AIN [6], turns each sighting into a fingerprint. Sightings are linked into short pieces that stop at every doubt.
3. **Join.** Pieces are joined into identities using the fingerprint, 16 yes/no visual details checked by Qwen2.5-VL-3B [7] (cap, long hair, short sleeves and so on), and the rule that nobody is in two places at once.
4. **Glimpses.** A piece with only one or two sightings is kept if it clearly resembles one known person.
5. **Answer.** Qwen2.5-VL-3B reads the notes about the marked person. For questions about actions it also sees up to 8 frames with that person marked.

The system sees the whole video before it decides. It cannot be used for live tracking in this form.

## 4. Experiments

### 4.1 Who is who

- **Data:** the official CHIRLA tracking test set, 8 recordings with 7 cameras each. The two training recordings were used for development, and one change (glimpses) was chosen on them.
- **Measures:** IDF1 [8], which rewards keeping one identity per person, is the main one; HOTA [9] and MOTA as well, computed with TrackEval [10]. *Returns* are the 1,153 times somebody comes back after more than 5 seconds away: how many get their old identity?
- **Comparison:** BoT-SORT with appearance matching, at the default settings of Ultralytics [11] except that correction for camera motion is off because the cameras are fixed. It ran with the small detector of the published results (YOLO11n) and with a much larger one (YOLO11x).

### 4.2 Questions

- **CHIRLA, 269 questions, the main test.** A person is marked with a box. When do they first leave (62)? When do they come back (54)? How many times are they in view (84)? Is the person marked at another moment the same one (69)?
- **MEVA [12], 64 questions, a small second check.** What does the marked person do at a given time (49)? Which of the marked people picks up or puts down an object (15)? Five 30-minute videos were chosen by a fixed rule; one gave no usable questions.
- **Baselines**, all with the same question and marked image: 32 evenly spaced frames; the 32 frames that CLIP [13] finds most similar to the marked person; the 7B version of the model, compressed to 4 bits [14], with even frames; and the question alone. MEVA adds `near`: frames from within 15 seconds of the asked time.
- **Two readers of the memory.** The main method is the 3B model reading the notes. Next to it, a simple program looks the answer up; if the marked person was never tracked it gives no answer, which counts as wrong.
- **Label check.** The author checked 45 test questions without seeing the methods' answers: 38 right, 2 wrong, 5 impossible to tell. Of the 40 judged, 5% were wrong (95% interval 1 to 17%). The check did not cover the "how many times" questions. Nothing was removed.

**Statistics.** 95% intervals come from a bootstrap over whole recordings, because the cameras of one recording film the same people. Question methods are also compared with the exact McNemar test, which treats questions as independent and is therefore the more optimistic of the two. No correction for multiple comparisons was made.

## 5. Results

### 5.1 Who is who

![IDF1 of the system, its reduced versions and BoT-SORT](figures/identity.png)

| Method | IDF1 | HOTA | MOTA | Returns: same identity | Returns: wrong person |
|---|---|---|---|---|---|
| **Full system** (main) | 68.7 | 57.9 | 59.3 | 40.5% | 10.3% |
| without visual details | 72.2 | 59.6 | 59.7 | 45.0% | 15.7% |
| without glimpses | 67.5 | 56.4 | 56.2 | 15.0% | 4.2% |
| without joining | 44.6 | 44.5 | 54.2 | 0.1% | 1.1% |
| BoT-SORT, YOLO11x | 48.7 | 55.6 | 81.2 | 0.1% | 3.7% |
| BoT-SORT, YOLO11n | 36.1 | 42.3 | 51.7 | 0.0% | 4.9% |
| Best published (BoT-SORT, YOLO11n) [1] | 42.5 | – | 68.8 | – | – |

- **Joining is what matters.** It adds 24.1 IDF1 points (interval 20.1 to 27.8). Without it the system is no better than BoT-SORT with the large detector.
- **The trackers are better at finding people.** BoT-SORT with YOLO11x has a far higher MOTA, since it looks at every frame and misses fewer people. This system's lead in HOTA is small (57.9 against 55.6).
- **Visual details did not pay off.** Section 5.4 follows this up. They cost 3.5 IDF1 points (2.2 to 4.8), and IDF1 was lower with them in all 8 recordings. They reduced returns given to the wrong person from 15.7% to 10.3%. They had been added because they removed mix-ups in the development video.
- **Many returns are still lost.** 34.8% of returning people are not tracked at all after the return, and 14.4% get a new identity.

### 5.2 Questions about people (CHIRLA)

![Accuracy on the CHIRLA questions](figures/questions.png)

| Method | All | Leaves | Returns | How often | Same person | Memory − this [95%] | p |
|---|---|---|---|---|---|---|---|
| **Memory, 3B model** (main) | 46.1 | 45 | 28 | 45 | 62 | – | – |
| Memory, program | 51.7 | 58 | 57 | 50 | 43 | −5.6 [−19.7, 3.9] | 0.14 |
| 3B, 32 retrieved frames | 37.9 | 39 | 33 | 27 | 54 | 8.2 [2.4, 16.9] | 0.043 |
| 3B, 32 even frames | 36.8 | 34 | 28 | 31 | 54 | 9.3 [1.1, 19.4] | 0.015 |
| 7B, 32 even frames | 33.8 | 13 | 24 | 27 | 68 | 12.3 [5.5, 22.7] | 0.003 |
| 3B, question only | 34.6 | 35 | 28 | 25 | 51 | 11.5 [4.8, 21.6] | 0.0006 |
| *Chance* | 31.4 | 25 | 25 | 25 | 50 | | |

- **The memory helps, moderately.** The model with the memory scores higher than every baseline, although the lead over retrieved frames (p = 0.043) is weak evidence given the number of comparisons, and the frame baselines are barely above the question alone.
- **A better detector is not enough.** The same 3B model reading BoT-SORT (YOLO11x) tracks scores 36.8% (difference 9.3, interval 1.4 to 16.7, p = 0.007); without joining it scores 35.7% (p = 0.0009).
- **Removing visual details changes nothing here** (45.4%, p = 0.85).
- **The small model is a weak reader.** On "when do they come back" the program gets 57% from the notes, while the 3B model reading the same notes stays close to chance (28%). The overall gap between the two readers is not significant.
- **The marked person was found for 199 of 269 questions.** On those, the program is right in 69.8% and the 3B model in 50.3%. On the other 70 the model can only guess (34.3%).
- **"Same person" scores mislead.** Half of the true answers are "No", and the 3B model without notes nearly always says "No", which alone gives 51%.

### 5.3 Questions about actions (MEVA)

| Method | Right of 64 | 95% interval |
|---|---|---|
| 3B, question only | 32.8% | 27.2 to 46.7 |
| **Memory, 3B model** (main) | 31.2% | 17.6 to 52.2 |
| 3B, 32 even frames | 29.7% | 26.8 to 40.0 |
| 7B, 32 even frames | 29.7% | 21.4 to 40.0 |
| 3B, 32 retrieved frames | 26.6% | 20.0 to 34.8 |
| 3B, frames near the asked time | 25.0% | 13.3 to 30.4 |
| *Chance* | 26.3% | |

**No method is clearly better than guessing, and the memory does not beat the question alone.** Losing the person is not the main cause: the memory found the marked people again in 51 of the 64 questions, but the model then answered only 15 of those 51 correctly. People are small in these videos and the actions last a second or two. In the cases inspected, the notes often say "standing" or "sitting" where the label says "puts down an object". With four videos, a moderate effect in either direction could also have been missed. On the 33 development questions the memory had scored 48.5%, which did not carry over.

### 5.4 Follow-up: visual details only in doubtful cases

The result in 5.1 led to a new rule. On the development videos, the answers about one person often differ by 0.3 to 0.4 between two pieces, on a scale from 0 to 1. Small differences are therefore noise, and above a similarity of about 0.86 no pair showed two people. The system now ignores the details when two pieces look at least 0.80 alike. Otherwise it ignores differences up to 0.2, unless a third piece that certainly shows somebody else looks as similar. The settings were chosen on the development videos and committed before one run on the test set.

| Method | IDF1 | HOTA | Returns: same identity | Returns: wrong person | Questions, 3B model | Questions, program |
|---|---|---|---|---|---|---|
| Details always (5.1, 5.2) | 68.7 | 57.9 | 40.5% | 10.3% | 46.1% | 51.7% |
| **Details in doubtful cases** | 70.4 | 58.8 | 44.0% | 11.9% | 47.2% | 52.4% |
| No details | 72.2 | 59.6 | 45.0% | 15.7% | 45.4% | 52.8% |

- **Better than before.** IDF1 rises by 1.7 points (interval 0.8 to 2.9), in 6 of the 8 recordings. The development videos had promised 3.5.
- **Not better than no details on IDF1.** Leaving the details out still scores 1.8 points higher (interval −0.1 to 3.6). In return, the new rule gives fewer returning people somebody else's identity (3.8 points fewer, interval 0.2 to 6.2). It is kept for that reason, and because leaving details out mixed up 14 of 39 people in the development video; the new rule mixed up none.
- **Questions do not change measurably** (3B model +1.1 points, interval −1.6 to 3.7, p = 0.61).
- **This is not an independent test.** The idea came from the results on these same videos, so 70.4 is a less strict number than 68.7. A fresh dataset would be needed to confirm it.

### 5.5 Cost

- **Identities:** 55 minutes of computing for 331 minutes of CHIRLA video, about 6 times faster than real time (RTX 5060 Ti, 16 GB).
- **Full memory** with descriptions, scene notes and summaries: about 16 minutes for a busy 30-minute video.
- **Per CHIRLA question** (median): 0.1 s with the memory, 7.4 s with 32 frames, 10.3 s with the 7B model. The memory pays its cost once per video.

## 6. Limitations

- **Offline against online.** The system uses the whole video; the trackers decide frame by frame and, by default, forget a lost person after about a second. Part of the advantage comes from this. An offline tracker with joining would be a fairer opponent and was not tested.
- **Detectors differ** (SAM 3.1 against YOLO11), and the BoT-SORT run with YOLO11n scores below the published result with the same detector (36.1 against 42.5 IDF1), so settings differ too.
- **The test set was used twice.** The follow-up in 5.4 was prompted by the first test results.
- **The questions suit the memory.** Presence, leaving and returning are exactly what it stores. They do not show that the system understands a video in general.
- **Few independent samples.** Eight recordings and four MEVA videos; bootstrap intervals from so few groups are rough.
- **Small models only.** Frame baselines with larger or hosted models might do better.
- **Objects are barely covered.** MEVA never links two events of one object, so "was it the same person who took it?" could not be tested.
- **One camera at a time**, fixed cameras, and no face recognition or sound.

## 7. Conclusion

Joining a person's separate appearances into one identity clearly improves long-term identity over an online tracker, and lets a 3B model answer more questions about leaving and returning than the same model with 32 frames. The gain is moderate, and it is lost when the question is about a brief action. Using visual details only in doubtful cases recovers about half of what they cost. Two steps remain: let a program, not the language model, read times and counts from the memory, and replace the way actions are recognised.

## Reproduce

Code: `scripts/fetch_chirla.py`, `eval_chirla.py`, `eval_chirla_botsort.py`, `fetch_meva_test.py`, `tune_details.py`, `make_questions.py`, `eval_questions.py`, `make_report.py`. Questions and label check: `data/benchmarks/people_questions_*.json`.

## References

1. Dominguez-Dager et al., *CHIRLA: Comprehensive High-resolution Identification and Re-identification for Large-scale Analysis*, 2025. [arXiv:2502.06681](https://arxiv.org/abs/2502.06681)
2. Aharon et al., *BoT-SORT: Robust Associations Multi-Pedestrian Tracking*, 2022. [arXiv:2206.14651](https://arxiv.org/abs/2206.14651)
3. Long et al., *Seeing, Listening, Remembering, and Reasoning: A Multimodal Agent with Long-Term Memory* (M3-Agent), 2025. [arXiv:2508.09736](https://arxiv.org/abs/2508.09736)
4. Luo et al., *Video-RAG: Visually-aligned Retrieval-Augmented Long Video Comprehension*, NeurIPS 2025. [arXiv:2411.13093](https://arxiv.org/abs/2411.13093)
5. Meta AI, *SAM 3: Segment Anything with Concepts*, 2025. [arXiv:2511.16719](https://arxiv.org/abs/2511.16719)
6. Zhou et al., *Learning Generalisable Omni-Scale Representations for Person Re-Identification*, TPAMI 2021. [arXiv:1910.06827](https://arxiv.org/abs/1910.06827)
7. Bai et al., *Qwen2.5-VL Technical Report*, 2025. [arXiv:2502.13923](https://arxiv.org/abs/2502.13923)
8. Ristani et al., *Performance Measures and a Data Set for Multi-Target, Multi-Camera Tracking*, ECCV Workshops 2016. [arXiv:1609.01775](https://arxiv.org/abs/1609.01775)
9. Luiten et al., *HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking*, IJCV 2020. [arXiv:2009.07736](https://arxiv.org/abs/2009.07736)
10. Luiten and Hoffhues, *TrackEval*, 2020. [code](https://github.com/JonathonLuiten/TrackEval)
11. Jocher and Qiu, *Ultralytics YOLO11*, 2024. [code](https://github.com/ultralytics/ultralytics)
12. Corona et al., *MEVA: A Large-Scale Multiview, Multimodal Video Dataset for Activity Detection*, WACV 2021. [arXiv:2012.00914](https://arxiv.org/abs/2012.00914)
13. Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
14. Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs*, 2023. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
