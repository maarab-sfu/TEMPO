"""Video memory tests that need no GPU.

A synthetic video shows a person in a blue top and green trousers who walks in, stands
still and leaves, a person in a red top who crosses later, and the first person coming
back after a long gap. Fakes stand in for SAM 3.1, Qwen2.5-VL and CLIP.
"""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import cv2
import numpy as np
from PIL import Image

from src.object_history.segmenter import Detection
from src.video_memory import ask as asking
from src.video_memory import colors as colours
from src.video_memory import describe as text
from src.video_memory import looks as details
from src.video_memory.actions import ACTIONS, LIMITS
from src.video_memory.build import MemoryConfig, Models, build_memory, load_memory
from src.video_memory.identity import IdentityConfig, join, views_of
from src.video_memory.looks import QUESTIONS
from src.video_memory.people import assign_identities, link_people, link_pieces, recognise_glimpses

WIDTH, HEIGHT, FPS, SECONDS = 320, 240, 5, 80
BLUE, GREEN, RED, BLACK = (200, 60, 20), (30, 140, 40), (30, 30, 210), (25, 25, 25)


def _blue_person(t):
    if 2 <= t < 8:
        return -30 + (t - 2) / 6 * 150      # walks in from the left
    if 8 <= t < 20:
        return 120                           # stands still
    if 20 <= t < 28:
        return 120 + (t - 20) / 8 * 230      # leaves on the right
    if 62 <= t < 75:
        return 60 + (t - 62) / 13 * 60       # comes back much later
    return None


def _red_person(t):
    if 30 <= t < 45:
        return 330 - (t - 30) / 15 * 380
    return None


def _draw(image, x, top, bottom):
    x = int(x)
    cv2.rectangle(image, (x, 100), (x + 30, 140), top, -1)
    cv2.rectangle(image, (x, 140), (x + 30, 185), bottom, -1)


def render(t, background):
    image = background.copy()
    blue, red = _blue_person(t), _red_person(t)
    if blue is not None:
        _draw(image, blue, BLUE, GREEN)
    if red is not None:
        _draw(image, red, RED, BLACK)
    return image


def make_video(path):
    tiles = (np.indices((HEIGHT, WIDTH)).sum(axis=0) // 16) % 2
    background = np.repeat((120 + 20 * tiles).astype(np.uint8)[:, :, None], 3, axis=2)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (WIDTH, HEIGHT))
    for index in range(FPS * SECONDS):
        writer.write(render(index / FPS, background))
    writer.release()


def _people(image):
    """Boxes of the drawn people: saturated or very dark pixels."""
    image = image.astype(np.int16)
    spread = image.max(axis=2) - image.min(axis=2)
    mask = ((spread > 60) | (image.max(axis=2) < 50)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    out = []
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if area >= 150:
            top = image[y + 5:y + h // 3, x:x + w].reshape(-1, 3).mean(axis=0)
            out.append(((float(x), float(y), float(x + w), float(y + h)), labels == label, top))
    return out


class FakeSegmenter:
    resolution = 672

    def __init__(self):
        self.encoded = 0

    def encode(self, image):
        self.encoded += 1
        return image

    @staticmethod
    def _grid(mask, size, grid):
        shape = (max(1, round(size[0] * grid)), max(1, round(size[1] * grid)))
        return cv2.resize(mask.astype(np.uint8), shape, interpolation=cv2.INTER_NEAREST) > 0

    def detect(self, encoding, prompt, threshold, image_size, grid, duplicate_iou=0.8):
        found = []
        for box, mask, top in _people(encoding):
            blue_top = top[0] > top[2] + 60
            red_top = top[2] > top[0] + 60
            score = 0.9
            if prompt != "person":
                wants_blue, wants_red = "blue" in prompt, "red" in prompt
                score = 0.8 if (wants_blue and blue_top) or (wants_red and red_top) else 0.05
            if score >= threshold:
                found.append(Detection(box, score, self._grid(mask, image_size, grid)))
        return found


def _colour_of(image):
    rgb = np.asarray(image.convert("RGB") if hasattr(image, "convert") else Image.open(image).convert("RGB"))
    rgb = rgb.astype(np.int16)
    blue = ((rgb[..., 2] - rgb[..., 0]) > 80).sum()
    red = ((rgb[..., 0] - rgb[..., 2]) > 80).sum()
    if max(blue, red) < 20:
        return "none"
    return "blue" if blue >= red else "red"


class FakeVLM:
    def __init__(self):
        self.calls = 0

    def answer_images_batch(self, images, question, max_new_tokens=64, system=None):
        self.calls += 1
        out = []
        for image in images:
            colour = _colour_of(image)
            if question == text.PERSON_PROMPT:
                out.append("A woman with short hair wearing a blue top and green pants." if colour == "blue"
                           else "A man wearing a red jacket and black pants.")
            elif question == text.SCENE_PROMPT:
                out.append(f"A tiled hallway; a person in {colour} is visible." if colour != "none"
                           else "An empty tiled hallway.")
            else:
                out.append("The person is standing in the hallway.")
        return out

    def yes_probability_batch(self, images, question, system=None):
        self.calls += 1
        asked = "blue" if "blue" in question else "red" if "red" in question else None
        return [0.9 if asked and _colour_of(image) == asked else 0.1 for image in images]

    def yes_probabilities(self, images, questions, system=None, batch=16):
        self.calls += 1
        return [[0.9 if _colour_of(image) == "red" and "a man" in q else 0.1 for q in questions] for image in images]

    def answer_text(self, prompt, max_new_tokens=256, system=None):
        self.calls += 1
        return "The woman in blue walks in, waits in the hallway and leaves to the right."

    def answer_video_frames(self, frames, question, max_new_tokens=256, **kwargs):
        self.calls += 1
        return "A"


class FakeClip:
    @staticmethod
    def _vector(index):
        vector = np.zeros(512, dtype=np.float32)
        vector[index] = 1.0
        return vector

    def encode_images(self, paths, batch_size=16):
        index = {"blue": 0, "red": 1, "none": 2}
        return np.stack([self._vector(index[_colour_of(path)]) for path in paths])

    def encode_text(self, texts):
        return np.stack([self._vector(0 if "blue" in t else 1 if "red" in t else 2) for t in texts])


class FakeReID:
    """Fingerprint = the share of blue, red and dark pixels."""

    def encode(self, crops):
        out = []
        for crop in crops:
            blue, _, red = crop.reshape(-1, 3).astype(float).mean(axis=0)
            vector = np.array([max(blue - red, 0), max(red - blue, 0), 5.0])
            out.append(vector / np.linalg.norm(vector))
        return np.array(out, dtype=np.float32)


class ParsingTests(unittest.TestCase):
    def test_time_ranges(self):
        cases = {
            "what does she do in the first 5 minutes of the video?": (0, 300),
            "what happens in the last 2 minutes": (1680, 1800),
            "between 2:00 and 4:30": (120, 270),
            "from 1 minute to 3 minutes": (60, 180),
            "after 10 minutes": (600, 1800),
            "before 0:45": (0, 45),
            "is there a dog at 12:30": (720, 780),
            "first two minutes": (0, 120),
        }
        for question, expected in cases.items():
            found = asking.parse_time_range(question, 1800)
            self.assertIsNotNone(found, question)
            self.assertEqual((round(found[0]), round(found[1])), expected, question)
        self.assertIsNone(asking.parse_time_range("who is at the ATM?", 1800))

    def test_routes(self):
        self.assertEqual(asking.route("what happened to the bag?"), ("object", "bag"))
        self.assertEqual(asking.route("who took the laptop"), ("object", "laptop"))
        self.assertEqual(asking.route("what happened to the woman in blue"), ("person", "woman in blue"))
        self.assertEqual(asking.route("female in blue top and green bottom"),
                         ("person", "female in blue top and green bottom"))
        self.assertEqual(asking.route("Tell me about the man with the red backpack who sits down"),
                         ("person", "man with the red backpack"))
        self.assertEqual(asking.route("what is the guy in the grey hoodie doing?"), ("person", "guy in the grey hoodie"))
        self.assertEqual(asking.route("summarize the video")[0], "scene")
        self.assertEqual(asking.route("how many people are there?")[0], "scene")

    def test_the_verb_is_not_part_of_the_person(self):
        for question, phrase in (("what is in kids hands?", "kids"), ("what is in the kid's hands?", "kid"),
                                 ("what does the kid pick up and what does he do throughout the video", "kid"),
                                 ("what is the boy holding", "boy"), ("is the woman in blue talking to anyone?", "woman in blue"),
                                 ("what is the man holding a red cup doing?", "man holding a red cup"),
                                 ("is the woman wearing a hat?", "woman wearing a hat")):
            self.assertEqual(asking.route(question), ("person", phrase), question)
        self.assertEqual(asking.route("are there any women in the video?")[0], "scene")

    def test_a_cut_off_answer_ends_with_a_whole_sentence(self):
        self.assertEqual(asking.whole_sentences("He sits. At 7:19, he gets up. At 12:2"), "He sits. At 7:19, he gets up.")
        for whole in ("He sits.", "He sits", ""):
            self.assertEqual(asking.whole_sentences(whole), whole)

    def test_what_needs_a_look(self):
        for question in ("what is in the kid's hands?", "what does he pick up?", "is the woman in blue talking to anyone?",
                         "where does the kid put the cars?", "is the kid wearing shoes?"):
            self.assertTrue(asking.needs_a_look(question, asking.route(question)[1]), question)
        for question in ("What does the female in blue top and green bottom do in the first 5 minutes of the video?",
                         "What does this person do between 24:36 and 25:06?", "When does she come and leave?",
                         "what does the guy in the black cap do throughout the video? When does he leave for good?",
                         "What does he do? Give me timestamps"):
            self.assertFalse(asking.needs_a_look(question, asking.route(question)[1]), question)

    def test_long_phases_get_more_looks(self):
        self.assertEqual(asking._looks_per_phase([(0, 51, 0)], 12), [6])
        self.assertEqual(asking._looks_per_phase([(0, 5, 0), (5, 45, 0)], 3), [1, 2])

    def test_pronouns_are_about_a_person(self):
        self.assertEqual(asking.route("what does he do throughout the video? give me timestamps as well"),
                         ("person", "he"))
        self.assertEqual(asking.route("When does she leave?"), ("person", "she"))
        self.assertEqual(asking.route("What happens there?")[0], "scene")

    def test_clothes_in_a_list(self):
        self.assertEqual(asking.person_phrase("What does the guy in the black jacket, black cap and blue jeans do?"),
                         "guy in the black jacket black cap and blue jeans")

    def test_sitting_runs_ignore_odd_and_unclear_looks(self):
        values = [0.1, 0.1, 0.9, 0.9, 0.1, 0.9, 0.5, 0.5, 0.5, 0.9, 0.1, 0.1, 0.1]
        self.assertEqual(asking.sitting_runs(list(enumerate(values))), [(2, 9)])

    def test_sitting_splits_a_stretch(self):
        track = [[float(t), 0, 0, 40, 100, 0.9] for t in range(61)]
        stretch = {"first_seen": 0.0, "last_seen": 60.0, "track": track,
                   "stops": [{"start": 0.0, "end": 60.0, "box": [0, 0, 40, 100]}]}
        self.assertEqual(asking.posture_phases(stretch, 8, [(10.0, 30.0), (40.0, 60.0)]),
                         [(0.0, 10.0, False), (10.0, 30.0, True), (30.0, 40.0, False), (40.0, 60.0, True)])
        self.assertEqual(asking.posture_phases(stretch, 8, []), [(0.0, 60.0, False)])

    def test_query_colours(self):
        self.assertEqual(colours.query_colors("female in blue top and green bottom"),
                         [("top", "blue"), ("bottom", "green")])
        self.assertEqual(colours.query_colors("man in a red jacket and black jeans"),
                         [("top", "red"), ("bottom", "black")])
        self.assertEqual(colours.query_colors("woman wearing blue"), [("any", "blue")])

    def test_colour_match(self):
        measured = [[("blue", 0.6), ("black", 0.3)], [("khaki", 0.5), ("gray", 0.4)]]
        self.assertAlmostEqual(colours.color_match([("top", "blue"), ("bottom", "green")], measured), 1.0)
        self.assertEqual(colours.color_match([("top", "red")], measured), 0.0)
        self.assertIsNone(colours.color_match([], measured))

    def test_region_colours_reads_dim_navy(self):
        image = np.full((100, 40, 3), 30, np.uint8)
        image[15:50] = (85, 45, 35)      # dim navy (BGR)
        image[50:92] = (60, 80, 75)      # dull olive
        top, bottom = colours.region_colors(image, (0, 0, 40, 100))
        self.assertEqual(top[0][0], "blue")
        self.assertIn(bottom[0][0], {"khaki", "green"})

    def test_description_match(self):
        wanted = colours.query_colors("woman in blue top and green bottom")
        self.assertEqual(asking.description_match(wanted, "A woman in a dark blue jacket and olive green pants."), 1.0)
        self.assertLess(asking.description_match(wanted, "A man in a red shirt and black jeans."), 0.2)


class IdentityTests(unittest.TestCase):
    config = IdentityConfig()

    @staticmethod
    def _person(axis, count, seed=0):
        rows = np.random.default_rng(seed).normal(0, 0.03, (count, 8)).astype(np.float32)
        rows[:, axis] += 1
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)

    def _piece(self, axis, start, count, x=0, seed=0, looks=None):
        box = (x, 0, x + 40, 100)
        return {"views": views_of(self._person(axis, count, seed), np.ones(count), self.config),
                "boxes": {start + i: box for i in range(count)}, "looks": looks,
                "span": (start, start + count - 1, box), "first_box": box}

    @staticmethod
    def _looks(**answers):
        """Answers to all questions: no, except for the given words."""
        return [next((v for word, v in answers.items() if word in q), 0.1) for q in QUESTIONS]

    def test_same_person_is_joined_after_a_long_gap(self):
        groups = join([self._piece(0, 0, 20), self._piece(1, 30, 20), self._piece(0, 900, 20, x=600, seed=1)],
                      self.config)
        self.assertEqual(groups[0], groups[2])
        self.assertNotEqual(groups[0], groups[1])

    def test_two_places_at_once_is_two_people(self):
        groups = join([self._piece(0, 0, 20), self._piece(0, 10, 20, x=600, seed=1)], self.config)
        self.assertNotEqual(groups[0], groups[1])

    def test_same_clothes_but_different_details_are_two_people(self):
        cap, headphones = self._looks(brim=0.8), self._looks(headphones=0.8, sleeved=0.7)
        pair = [self._piece(0, 0, 20, looks=cap), self._piece(0, 900, 20, seed=1, looks=headphones)]
        self.config = IdentityConfig(join_similarity=0.85, sure_similarity=2, clear_look=0)  # toy fingerprints are near-identical
        self.assertEqual(len(set(join(pair, self.config))), 2)
        pair[1]["looks"] = self._looks(brim=0.7)
        self.assertEqual(len(set(join(pair, self.config))), 1)

    @staticmethod
    def _view(x, alike):
        """A view with the given similarity to the first axis, the rest on axis ``x``."""
        view = np.zeros((1, 8), dtype=np.float32)
        view[0, 0], view[0, x] = alike, np.sqrt(1 - alike ** 2)
        return view

    def test_details_do_not_matter_when_the_look_is_certain(self):
        cap, headphones = self._looks(brim=0.9), self._looks(headphones=0.9, sleeved=0.9)
        before, after = self._piece(0, 0, 20, looks=cap), self._piece(0, 900, 20, looks=headphones)
        before["views"], after["views"] = self._view(1, 1.0), self._view(1, 0.9)
        self.assertEqual(len(set(join([before, after], IdentityConfig()))), 1)
        after["views"] = self._view(1, 0.78)
        self.assertEqual(len(set(join([before, after], IdentityConfig()))), 2)

    def test_small_differences_matter_only_with_a_rival(self):
        before = self._piece(0, 0, 20, looks=self._looks())
        after = self._piece(0, 900, 20, looks=self._looks(brim=0.3, headphones=0.3, beard=0.3))
        # Somebody else, there at the same time as the second piece, looks like the first one too.
        rival = self._piece(0, 900, 20, x=600, looks=self._looks(brim=0.9, headphones=0.9, beard=0.9))
        before["views"], after["views"], rival["views"] = self._view(1, 1.0), self._view(1, 0.7), self._view(2, 0.69)
        self.assertEqual(len(set(join([before, after], IdentityConfig()))), 1)
        self.assertEqual(len(set(join([before, after, rival], IdentityConfig()))), 3)

    def test_same_seat_a_moment_later_needs_less_proof(self):
        config = IdentityConfig(unknown_look=0.0)
        before, after = self._piece(0, 0, 20), self._piece(0, 25, 10)
        after["views"] = np.array([[0.63, 0.776, 0, 0, 0, 0, 0, 0]], dtype=np.float32)  # alike, not enough
        self.assertEqual(len(set(join([before, after], config))), 1)
        after["first_box"] = (500, 0, 540, 100)  # somewhere else
        self.assertEqual(len(set(join([before, after], config))), 2)

    def test_double_detection_is_one_person(self):
        groups = join([self._piece(0, 0, 20), self._piece(0, 10, 20, x=2, seed=1)], self.config)
        self.assertEqual(groups[0], groups[1])


class DetailTests(unittest.TestCase):
    """Choosing somebody by cap, headphones or hood."""

    @staticmethod
    def _people(**clearest):
        rows = [{"identity": n, "observations": 9, "looks": IdentityTests._looks(**{word: 0.55})}
                for n, word in enumerate(clearest.values())]
        return rows + [{"identity": 50 + n, "observations": 9, "looks": IdentityTests._looks()} for n in range(8)]

    def test_words_become_details(self):
        names = [name for _, name, _ in details.asked_details("man with the black cap, dark top and blue jeans")]
        self.assertEqual(names, ["a man", "a cap", "blue jeans"])
        self.assertEqual(details.asked_details("red cup"), [])

    def test_a_cap_is_not_headphones(self):
        people = self._people(a="brim", b="headphones")
        found = details.match(details.asked_details("person with headphones"), details.of_people(people))
        self.assertEqual((found[0]["headphones"], found[1]["headphones"]), (0.0, 1.0))

    def test_nobody_has_it(self):
        found = details.match(details.asked_details("person with a beard"), details.of_people(self._people()))
        self.assertEqual({v["a beard"] for v in found.values()}, {0.0})

    def test_memories_without_details(self):
        self.assertEqual(details.match(details.asked_details("a cap"), details.of_people([{"identity": 1}])), {})

    def test_sitting_still_is_not_getting_up(self):
        def stretch(box):
            rows = [[t, 0, 0, 50, 80, 1] for t in range(20)] + [[t, *box, 1] for t in range(20, 30)]
            return {"track": rows + [[t, 0, 0, 50, 80, 1] for t in range(30, 50)]}
        for box, spans in (((0, 0, 50, 82), [(0, 49)]), ((0, -50, 50, 80), [(0, 19), (30, 49)])):
            track = stretch(box)
            self.assertEqual(asking._really_rises([(track, 0, 19), (track, 30, 49)]), spans)


class LinkTests(unittest.TestCase):
    """Synthetic detections: (x, fingerprint axis) per person and second."""

    @staticmethod
    def _scan(seconds):
        samples, vectors = [], {}
        for index, row in enumerate(seconds):
            people = []
            for x, axis in row:
                vectors[index, len(people)] = np.eye(4, dtype=np.float32)[axis]
                people.append(SimpleNamespace(box=(x, 0, x + 40, 100), score=0.9))
            samples.append(SimpleNamespace(index=index, t=float(index), people=people))
        return SimpleNamespace(samples=samples), vectors

    def _link(self, seconds):
        return link_people(*self._scan(seconds))

    def _glimpses(self, seconds):
        """(tracks, glimpses recognised as somebody in them)"""
        tracks, glimpses = link_pieces(*self._scan(seconds))
        assign_identities(tracks, (1000, 400))
        return tracks, recognise_glimpses(tracks, glimpses, (1000, 400))

    def test_a_glimpse_of_a_known_person_is_kept(self):
        tracks, kept = self._glimpses([[(100, 0), (500, 1)]] * 10 + [[]] * 10 + [[(800, 1)]])
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].identity, next(t.identity for t in tracks if t.first.box[0] == 500))

    def test_a_glimpse_of_a_stranger_is_dropped(self):
        self.assertEqual(self._glimpses([[(100, 0)]] * 10 + [[]] * 10 + [[(800, 2)]])[1], [])

    def test_a_glimpse_is_not_somebody_seen_elsewhere_at_that_moment(self):
        self.assertEqual(self._glimpses([[(100, 0)]] * 10 + [[(100, 0), (800, 0)]] + [[(100, 0)]] * 5)[1], [])

    def test_people_who_cross_are_not_swapped(self):
        tracks = self._link([[(30 * t, 0), (270 - 30 * t, 1)] for t in range(10)])
        self.assertGreaterEqual(len(tracks), 2)
        for track in tracks:
            self.assertEqual(len({int(np.argmax(o.vector)) for o in track.observations}), 1)

    def test_somebody_else_on_the_same_seat_is_a_new_track(self):
        tracks = self._link([[(0, 0)]] * 5 + [[(0, 1)]] * 5)
        self.assertEqual([len(t.observations) for t in tracks], [5, 5])

    def test_a_walker_without_overlap_is_followed(self):
        tracks = self._link([[(70 * t, 0)] for t in range(6)])
        self.assertEqual([len(t.observations) for t in tracks], [6])

    def test_two_lookalikes_nearby_stay_undecided(self):
        tracks = self._link([[(0, 0)]] * 3 + [[(60, 0), (-60, 0)]] * 3)
        self.assertEqual(len(tracks), 3)

    def test_double_detections_count_once(self):
        tracks = self._link([[(0, 0), (3, 0)]] * 4)
        self.assertEqual([len(t.observations) for t in tracks], [4])


class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.video = root / "hallway.avi"
        make_video(cls.video)
        cls.segmenter, cls.vlm = FakeSegmenter(), FakeVLM()
        cls.models = Models(segmenter=cls.segmenter, vlm=cls.vlm, clip=FakeClip(), reid=FakeReID(),
                            actions=lambda: None)
        cls.cache = root / "memory"
        cls.folder = build_memory(cls.video, cls.cache, MemoryConfig(scene_seconds=10.0), cls.models)
        cls.memory = load_memory(cls.folder)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_people_are_tracked_with_their_story(self):
        people = self.memory["people"]
        self.assertEqual(len(people), 3, [(p["first_seen"], p["last_seen"]) for p in people])
        first = people[0]
        self.assertEqual(first["enters"], "left")
        self.assertEqual(first["leaves"], "right")
        self.assertTrue(any(6 <= s["start"] <= 10 and s["end"] >= 18 for s in first["stops"]), first["stops"])
        self.assertEqual(first["colors"][0][0][0], "blue")
        self.assertIn("blue top", first["description"])

    def test_scenes_and_summaries(self):
        self.assertEqual(len(self.memory["scenes"]), 8)
        self.assertEqual(len(self.memory["minutes"]), 2)
        self.assertTrue(self.memory["summary"])

    def test_second_build_is_cached(self):
        encoded, calls = self.segmenter.encoded, self.vlm.calls
        build_memory(self.video, self.cache, MemoryConfig(scene_seconds=10.0), self.models)
        self.assertEqual((self.segmenter.encoded, self.vlm.calls), (encoded, calls))

    def test_person_question_in_a_window(self):
        result = asking.ask(self.folder, "What does the woman in the blue top do in the first 30 seconds?", self.models)
        self.assertEqual(result["route"], "person")
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["person"]["tracks"], [self.memory["people"][0]["id"]])
        self.assertTrue(any("comes in from the left" in fact for fact in result["facts"]), result["facts"])
        for item in result["evidence"]:
            self.assertTrue((Path(result["run_dir"]) / item["image"]).is_file())

    def test_recognised_actions_are_told_at_their_time(self):
        def recogniser(info, moments):
            out = np.zeros((len(moments), len(ACTIONS)))
            out[[round(t) == 9 for t, _ in moments], ACTIONS.index("picks up an object")] = 0.99
            return out

        models = Models(segmenter=self.segmenter, vlm=self.vlm, clip=FakeClip(), reid=FakeReID(), actions=lambda: recogniser)
        with mock.patch.dict(LIMITS, {"picks up an object": 0.5}):
            result = asking.ask(self.folder, "What does the woman in the blue top do in the first 30 seconds?", models)
        told = [fact for fact in result["facts"] if "At 0:09: picks up an object." in fact]
        self.assertEqual(len(told), 1, result["facts"])
        shown = [e for e in result["evidence"] if e.get("action")]
        self.assertEqual([e["caption"] for e in shown], ["picks up an object"])
        self.assertTrue((Path(result["run_dir"]) / shown[0]["image"]).is_file())

    def test_a_question_about_a_second_gets_the_likeliest_action(self):
        def recogniser(info, moments):
            out = np.zeros((len(moments), len(ACTIONS)))
            out[[abs(t - 9) < 1 for t, _ in moments], ACTIONS.index("puts down an object")] = 0.9
            return out

        models = Models(segmenter=self.segmenter, vlm=self.vlm, clip=FakeClip(), reid=FakeReID(), actions=lambda: recogniser)
        result = asking.ask(self.folder, "What does the woman in the blue top do at 0:09?", models)
        self.assertTrue(result["answer"].startswith("At 0:09 it looks like this person puts down an object."), result["answer"])
        later = asking.ask(self.folder, "What does the woman in the blue top do at 0:14?", models)
        self.assertNotIn("it looks like", later["answer"])  # not sure enough: nothing is said

    def test_a_glimpse_does_not_decide_who_is_meant(self):
        def person(identity, description, count, **more):
            return {"identity": identity, "description": description, "first_seen": 0.0, "last_seen": float(count),
                    "observations": count, "colors": [[], []], "looks": None, **more}

        people = [person(1, "a man in a black jacket", 40), person(2, "a woman in a red coat", 40),
                  person(1, "a woman in a red coat", 1, glimpse=True)]
        memory = SimpleNamespace(people=people, people_clip=np.zeros((0, 4)))
        ranked = asking.score_people(memory, "woman in a red coat", (0.0, 60.0))
        self.assertEqual([r[1] for r in ranked], [1, 0])
        alone = SimpleNamespace(people=people[2:], people_clip=np.zeros((0, 4)))
        self.assertEqual(len(asking.score_people(alone, "woman in a red coat", (0.0, 60.0))), 1)

    def test_person_fragments_are_grouped(self):
        result = asking.ask(self.folder, "What does the woman in the blue top do?", self.models)
        ids = [p["id"] for p in self.memory["people"]]
        self.assertEqual(result["person"]["tracks"], [ids[0], ids[2]])
        self.assertTrue(any("not tracked" in fact for fact in result["facts"]), result["facts"])

    def test_the_story_is_the_same_from_any_piece(self):
        first, _, back = self.memory["people"]
        self.assertEqual(first["identity"], back["identity"])
        result = asking.ask_about_person(self.folder, "When does she come and leave?", back["id"], self.models)
        self.assertTrue(result["answer"].startswith("They came in from the left edge of the picture at 0:03."),
                        result["answer"])
        self.assertEqual(len(result["facts"]), 2)

    def test_presence_is_read_from_the_times_without_the_model(self):
        calls = self.vlm.calls
        she = self.memory["people"][0]["id"]
        result = asking.ask_about_person(self.folder, "Does she come back?", she, self.models)
        self.assertTrue(result["answer"].startswith("Yes. They left at the right edge of the picture at"), result["answer"])
        self.assertEqual(self.vlm.calls, calls)
        self.assertTrue(result["evidence"])
        for item in result["evidence"]:
            self.assertTrue((Path(result["run_dir"]) / item["image"]).is_file())
        there = asking.ask_about_person(self.folder, "Is she there at 0:10?", she, self.models)
        self.assertEqual(there["answer"], "Yes, they were in view at 0:10.")
        red = asking.ask(self.folder, "When is the man in red in view?", self.models)
        low = red["facts"][0]
        self.assertEqual(red["person"]["tracks"][0], self.memory["people"][1]["id"], low)
        away = asking.ask(self.folder, "Is the man in red there at 0:05?", self.models)  # only she is in view then
        self.assertEqual(away["person"]["identity"], red["person"]["identity"])
        self.assertTrue(away["answer"].startswith("No, I did not see them at 0:05."), away["answer"])

    def test_vague_question_asks_which_person(self):
        result = asking.ask(self.folder, "What does this person do?", self.models)
        self.assertEqual(result["status"], "which_person")
        self.assertEqual(len(result["candidates"]), 2)  # two people, although there are three tracks
        self.assertNotIn("person", result)
        only = asking.ask(self.folder, "What does this woman do?", self.models)
        self.assertEqual(only["status"], "answered")

    def test_he_and_she_follow_the_conversation(self):
        unknown = asking.ask(self.folder, "What does he do? Give me timestamps", self.models)
        self.assertEqual(unknown["person"]["tracks"], [self.memory["people"][1]["id"]])  # the only man
        she = self.memory["people"][0]
        result = asking.ask(self.folder, "What does she do? Give me timestamps", self.models, last_person=she["id"])
        self.assertEqual(result["person"]["identity"], she["identity"])
        self.assertTrue(result["same_person"])
        self.assertIn("\u2022 0:03-", result["answer"])

    def test_question_about_something_visible(self):
        result = asking.ask(self.folder, "What is the woman in the blue top holding?", self.models)
        self.assertEqual((result["route"], result["status"]), ("person", "answered"))
        self.assertIn("Seen most clearly at 0:03", result["answer"])
        self.assertEqual(len(result["evidence"]), 8)
        for item in result["evidence"]:
            self.assertTrue((Path(result["run_dir"]) / item["image"]).is_file())

    def test_other_person(self):
        result = asking.ask(self.folder, "what does the man in red do?", self.models)
        self.assertEqual(result["person"]["tracks"], [self.memory["people"][1]["id"]])

    def test_scene_questions(self):
        summary = asking.ask(self.folder, "Summarize the video", self.models)
        self.assertEqual(summary["route"], "scene")
        self.assertTrue(summary["answer"])
        self.assertTrue(summary["evidence"])
        specific = asking.ask(self.folder, "Is anyone wearing red at 0:35?", self.models)
        self.assertEqual(specific["window"], [5.0, 65.0])
        for item in specific["evidence"]:
            self.assertTrue((Path(specific["run_dir"]) / item["image"]).is_file())

    def test_object_questions_are_handed_off(self):
        result = asking.ask(self.folder, "What happened to the bag?", self.models)
        self.assertEqual((result["route"], result["status"]), ("object", "needs_object_history"))


class ApiTests(unittest.TestCase):
    """The ask endpoint end to end, with the fakes standing in for the models."""

    @classmethod
    def setUpClass(cls):
        import time

        from fastapi.testclient import TestClient

        from src.api import video_memory as api
        from src.api.main import app

        cls.time = time
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        video = root / "hallway.avi"
        make_video(video)
        cls.api, cls.saved = api, (api.CACHE, api._video, api.models)
        api.CACHE = root / "memory"
        api._video = lambda video_id: video
        fakes = Models(segmenter=FakeSegmenter(), vlm=FakeVLM(), clip=FakeClip(), reid=FakeReID(),
                            actions=lambda: None)
        api.models = lambda: fakes
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        cls.api.CACHE, cls.api._video, cls.api.models = cls.saved
        cls.tmp.cleanup()

    def _wait(self, job_id):
        for _ in range(200):
            job = self.client.get(f"/api/ask/jobs/{job_id}").json()
            if job["status"] in {"done", "failed"}:
                return job
            self.time.sleep(0.1)
        self.fail("the job did not finish")

    def test_ask_builds_the_memory_then_answers(self):
        response = self.client.post("/api/videos/demo/ask", json={"question": "What does the woman in the blue top do?"})
        self.assertEqual(response.status_code, 202)
        job = self._wait(response.json()["job_id"])
        self.assertEqual(job["status"], "done", job.get("error"))
        result = job["result"]
        self.assertEqual(result["route"], "person")
        self.assertNotIn("run_dir", result)
        self.assertEqual(self.client.get("/api/videos/demo/memory").json()["status"], "ready")
        image = result["evidence"][0]["image"]
        self.assertEqual(self.client.get(f"/api/ask/jobs/{job['job_id']}/files/{image}").status_code, 200)
        self.assertEqual(self.client.get(f"/api/ask/jobs/{job['job_id']}/files/..%2Fanswer.txt").status_code, 404)
        self.assertEqual(self.client.get(f"/api/ask/jobs/{job['job_id']}/files/answer.txt").status_code, 400)

        other = result["candidates"][-1]["id"]
        response = self.client.post("/api/videos/demo/ask", json={"question": "What does this person do?",
                                                                    "person_id": other})
        job = self._wait(response.json()["job_id"])
        self.assertEqual(job["result"]["person"]["id"], other)


if __name__ == "__main__":
    unittest.main()
