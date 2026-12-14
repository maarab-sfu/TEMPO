# Evaluation protocol

Written on 2026-12-12, before the system was run on any test video. Changes made later are listed at the end.

## Question

Does remembering who is who let a small local model answer questions about people and objects in long
video better than the same model shown sampled or retrieved frames?

## Frozen system

- Code under `src/` at commit `6c56f4b`, default settings. Nothing is tuned after this point.
- Bugs that stop a run may be fixed; each fix is listed below and every affected result is run again.
- Development data: MEVA bus.G331, 2018-03-15 14:50-15:20. It is never reported as a test result.

## Test 1: who is who (CHIRLA)

- Test set: the official one, 8 sequences and 56 videos. The training sequences `seq_004` and `seq_026` are
  used only to check that the scripts work.
- Methods: the full system; the system without visual details; without joining pieces after a gap;
  BoT-SORT with appearance matching. The published leaderboard (best IDF1 42.54) is quoted as reported.
- Official setting: every frame, IoU 0.5, MOTA and IDF1. The system looks once per second, so its boxes are
  interpolated between sightings at most 2.1 s apart.
- Main measure: IDF1. Also HOTA, and recall of returns: of all people who come back after more than 5 s away,
  how many get their old identity back.
- Differences between methods: 95% intervals from a bootstrap over the 8 sequences, because the 7 cameras of a
  sequence film the same people.
- To state in the report: the detectors differ (SAM 3.1 against YOLO11n), and the system sees the whole video
  before deciding while the trackers decide frame by frame.

## Test 2: questions

- Answers come from the labels by a fixed program. Nobody writes answers by hand.
- CHIRLA, a person marked by a box at a given moment: when do they first leave, do they come back, how often,
  and is the person marked at another moment the same one?
- MEVA, five unseen 30-minute videos: who put the object down or picked it up, was it the same person, and what
  does the marked person do at a given time?
- MEVA videos are chosen by rule: for each camera, the 30-minute stretch with the most labelled hand-overs; keep
  10 to 60 hand-overs (more means ball games), leave out the development video, take the top five:
  school.G638 (03-15 14:50), school.G330 (03-13 16:05), hospital.G436 (03-13 15:50), school.G336 (03-13 15:55),
  bus.G508 (03-15 15:30).
- Every question has fixed options in random order, so scoring needs no judge. Chance level is reported.
- Baselines, all given the same question and the same marked image: Qwen2.5-VL-3B with evenly spaced frames,
  Qwen2.5-VL-3B with frames retrieved by CLIP, and Qwen2.5-VL-7B (compressed) with evenly spaced frames.
- A question-only run (no video) shows how much can be guessed.
- Differences: paired bootstrap over videos, and the exact McNemar test.

## Reporting

- All tests that were planned are reported, including the ones the system loses.
- MEVA labels the people in annotated activities, not every bystander. It is not used to count identity mistakes.

## Changes

- 2026-12-12, before any run: the rule for choosing MEVA videos was worded loosely. Exact form: look at every
  30-minute stretch of every camera and day, take the best stretch of each camera-day, drop those outside 10 to 60
  hand-overs and the development video, and take the top five. The chosen videos did not change. Two start a few
  seconds later than listed (hospital.G436 at 15:50:02, school.G336 at 15:55:03).
- 2026-12-12, after the practice sequence `seq_004` and before any test score: CHIRLA's test videos were run but not
  scored. On `seq_004` the detector finds 99% of larger, uncut people, but linking keeps 71% of those sightings,
  because pieces with fewer than three sightings are dropped. Returns also count as "wrong" whenever the identity
  after the return mostly followed somebody else, even if it is the same identity as before.
- 2026-12-12, before any test score: the system was improved and frozen a second time. Pieces with one or two
  sightings ("glimpses") are now kept when they look like one known person (similarity at least 0.70) and 0.05 more
  like them than like anybody else who was not elsewhere at that moment. Chosen on `seq_004`, confirmed on `seq_026`
  (IDF1 62.5 to 66.3, returns with the same identity 14.5% to 38.3%, wrong ones 0.5% both). The bus video kept 0 of 39
  people mixed. Both versions are reported on the test set: `full` (new) and `no_glimpses` (frozen first, `6c56f4b`).
- 2026-12-12: interpolation now also joins sightings of one person across pieces, as the rule above always said; the
  script had done so only within a piece. This applies to every version of the system.
- The planned comparison "without visual details" keeps the glimpses, so that one thing changes at a time. On the
  practice sequences it has a higher IDF1 than the full system (69.0 against 67.2) but more returns with a wrong
  identity (8.2% against 2.5%). The full system stays the main one.
- 2026-12-12, before any test score: on the bus (development) video, glimpses could win the search for a described
  person (9 of 10 found fell to 7 of 10). Glimpses no longer take part in that search unless nothing else is
  available; they only add to the timeline of a person already found. The repeated test gave 9 of 10 again, with 8 of
  8 people tracked when leaving through a door (0.62 before glimpses). Sitting down fell from 0.75 to 0.62 tracked,
  and several story scores moved both ways. Who-is-who results are not affected. **The system is frozen here.**
- 2026-12-12, before any method answered a test question: the question rules were made exact in
  `scripts/make_questions.py`, from the labels only.
  - MEVA gives every activity its own person number, so its labels rarely say who is the same person, and no object
    has two labelled events. "Was it the same person?" cannot be asked there. Numbers whose boxes coincide are joined,
    and a question is made only if the person can be marked at least 10 s away from the asked moment. This leaves 64
    questions (hospital.G436 gives none), so **CHIRLA is the main question test and MEVA a small second check**.
  - CHIRLA: at most two questions of each kind per video. Wrong times are moments when somebody really left or came
    back, where possible. The right answer is spread over the places in time order, so that "the earliest" is no
    better than a guess. The number of visits is asked in four ranges.
  - Extra baseline `near` for MEVA: frames from 15 s before to 15 s after the asked time. It is stronger than evenly
    spaced frames, which rarely show the right moment of a 30-minute video.
  - Every method picks the option whose letter the model finds most likely.
  - Main method: `notes`, the same 3B model reading the memory's notes about the marked person. `lookup`, a program
    reading the same notes, is reported next to it, also with the tracks of BoT-SORT and the reduced systems. If the
    marked person was not tracked, `lookup` gives no answer, which counts as wrong.
  - The marked person must be at least 80 pixels tall, not covered by somebody else, and not cut at the top. The last
    rule was added after looking at practice images that showed only legs; the practice and test questions were then
    made again. The test has 269 CHIRLA and 64 MEVA questions.
- Seen on the practice sequences with the final 112 practice questions (chance 31%): `lookup` 50% right, 33% before
  glimpses, 18% without joining, 53% without visual details. With the first set of practice questions: 50%, 20%, 13%
  and 56%. The full system stays the main one.
- 2026-12-13, while the test questions were being answered and before any score was seen: the author checked 45 test
  questions by eye (`scripts/make_label_check.py`; answers of the methods not shown). 38 right, 2 wrong, 5 could not be
  told from the pictures: of the 40 judged, 5% wrong (95% interval 1 to 17%). `visits` questions were not in the sample.
  No question was changed or removed. Verdicts: `data/benchmarks/people_questions_label_check.json`.
- 2026-12-13, after the question test: no method and no question was changed. The report adds three analyses that were not
  planned: accuracy split by whether the marked person was found, how often each method answers "No" to "same person",
  and intervals for the lookup program. They explain results and are not tests.

## Follow-up: visual details only in doubtful cases

Written on 2026-12-13, after the report and before the new rule was run on any test video.

- **This is not an independent test.** The idea comes from the test result that details lower IDF1, and the test videos
  have been used once. Only the settings are free of the test set. The results above stay the main ones.
- New rule in `src/video_memory/identity.py`. Details are ignored when two pieces look at least 0.80 alike without them.
  Otherwise a difference of up to 0.2 is ignored as noise, unless somebody who is certainly another person looks as
  alike, give or take 0.06; then all of it counts.
- Chosen with `scripts/tune_details.py` on development videos only: the CHIRLA training sequences and the bus video. The
  rule for choosing was fixed before the first score: the highest IDF1 with nobody mixed up on the bus video and at most
  5% of returns given to the wrong person. Three rounds were tried: sure and clear; those with other weights; and those
  with the rival rule. The third was added after seeing that the first two mixed people up.
- Development results, old rule against new (boxes compared twice a second): IDF1 68.4 to 71.9, wrong returns 2.5% to
  2.7%, people mixed up on the bus 0 of 39 both times. Settings with a higher IDF1 (up to 72.7) mixed up 7 to 11 people
  there. On the bus, 9 of 10 described people are found both times. Practice questions: 3B model 48.2% both times,
  program 50.0% to 52.7%.
- One run on the test set, as method `doubtful`: IDF1 against `full` and `no_details` with the same bootstrap, and the 269
  CHIRLA questions with the 3B model and the program. The MEVA questions are not repeated. Whatever comes out is reported,
  and nothing is tuned afterwards.
- 2026-12-13, result of that one run: IDF1 70.4, against 68.7 for `full` (difference 1.7, 95% interval 0.8 to 2.9) and 72.2
  for `no_details` (-1.8, -3.6 to 0.1). Returns with a wrong identity: 11.9%, 10.3% and 15.7%. Questions: 3B model 47.2%
  (46.1% before, p = 0.61), program 52.4% (51.7% before, p = 0.79). The rule is kept; nothing was tuned afterwards.

## Test 3: short actions

Written on 2026-12-13, before any recogniser was trained and before any of these test videos was downloaded.

- Why: in test 2 no method was better than guessing on MEVA's actions. Half of the "picks up" and "puts down" labels last
  less than 0.6 s, while the system looks once per second, and the development video had no question about them.
- New part: a close-up of one person, 16 pictures over 2 s, is given to a video model that was taught MEVA's ten actions
  (`src/video_memory/actions.py`, `scripts/train_actions.py`).
- Learning: 150 five-minute clips of 5, 7, 9, 11 and 12 March 2018, without the cameras used for validation and test.
  Validation: bus.G331 and school.G336 on 15 March. All choices are made there. The videos of test 2 are from 13 and 15
  March and are not used for learning either.
- Test videos: six cameras that were never used, school.G339, bus.G506, school.G424, hospital.G341, bus.G505 and
  school.G328. From each, the 30-minute stretch on 13 or 15 March with the most labels of picking up, putting down,
  sitting down and standing up (the earliest if equal).
- bus.G506 shows the same room at the same time as the validation camera bus.G331, from another side. Results are also
  given without it.
- Questions, made by `scripts/make_questions.py` from the labels: four actions to choose from, at most 12 questions of one
  action per video. `now`: the person is marked at the asked moment; this is the main measure, because it asks only
  about the action. `what`: the person is marked at least 10 s away, as in test 2, so they must also be found again.
- Methods: the question alone; the 3B model with 32 frames around the moment; the memory as it is today (`notes`); the
  3B model with the close-up; the new recogniser on the system's own tracks, not on the labelled boxes.
- Main comparison: the recogniser against `notes` on `now`, accuracy averaged over the actions so that frequent ones do not
  dominate, 95% interval from a bootstrap over the cameras. It goes into the system only if that interval is above zero.
- One run. Whatever comes out is reported.

Fixed on 2026-12-13 before the test videos were looked at or run:

- Recogniser: V-JEPA 2 ViT-L, its last 4 of 24 layers, its pooling and a new last layer taught for 6 rounds of 6,000
  close-ups; round 4 kept, the best on validation (average precision 77.2). Weights SHA-256 `6f4b2bf02e52426d…`.
- An answer is the option with the highest mean over three close-ups, at -0.5, 0 and +0.5 s.
- Validation, labelled boxes, right action among four, averaged over the actions: recogniser 93.0%, 3B model 69.4% (the
  latter on at most 60 close-ups of each action).
- Development questions on bus.G331, the system's own tracks, `now`, averaged over the actions: question alone 21.0%,
  32 frames 33.5%, 3B model with the close-up 70.2%, `notes` 71.0%, recogniser 92.5%.

Added on 2026-12-13 after counting the questions and before any result on these videos was seen:

- The rules above give only 90 questions of the kind `now`, 64 of them from bus.G506, and none from school.G328: in most of
  these cameras people stand far away, and a marked person must be at least 80 pixels tall. The test and the rule for
  using the recogniser stay as they are; with so few cameras its interval says little about new ones.
- Second set, `actions_small`: the same videos and rules, `now` only, people 60 to 80 pixels tall (60 was the smallest in
  training). It shows whether the result holds on the other cameras and for small people. It is reported next to the main
  test and does not change the decision.

Results of both sets were then seen: the recogniser passed. Added on 2026-12-13 before looking at anything below on the test
videos:

- The test gives four options; TEMPO itself has none. Two further measures, chosen on bus.G331 and run once on the six
  test cameras:
  - *Unasked:* which reported actions are right, and how many labelled ones are found, with the recogniser looking once
    a second (`scripts/eval_action_timeline.py`). On bus.G331 picking up, putting down, the doors and talking on a phone
    were mostly false alarms at every limit, so TEMPO never reports them unasked. Limits of the others: sits down,
    stands up, uses a phone and talks to another person 0.9, reads a document 0.4 (75 to 77% right there).
  - *Asked about a moment:* the first choice among all ten actions (`scripts/eval_action_moment.py`); on bus.G331 77%
    right, and 82% when it is at least 50% sure, which is when TEMPO says it.
- These do not change the decision above; they say how far it carries over to the app.

Results, 2026-12-13 (one run each, nothing changed afterwards; full tables in section 5.5 of the report):

- Main test: recogniser 92.5%, `notes` 54.2%, difference 38.3 points, interval 32.2 to 83.9. It is above zero, so the
  recogniser became part of the system. Without bus.G506: 81.7% and 34.3%, difference 47.3 (25.6 to 100.0).
- `actions_small`: 98.4% and 33.9%. `what`, only 6 questions: 6 and 4 right.
- First choice among ten: 79% of 90 and 85% of 73; when at least 50% sure, 79% and 85%.
- Unasked: lower than on bus.G331 and incomplete, most of all for talking to somebody.
