"""Object history pipeline tests that need no GPU.

The end-to-end test renders a small synthetic video (a person puts a blue box down, a
different person takes it later and walks off) and runs the real pipeline with a
colour-blob segmenter standing in for SAM 3.1.
"""
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from src.object_history import handoff as hf
from src.object_history.geometry import box_iou, format_time, rle_decode, rle_encode
from src.object_history.report import identity_verdict, question_intent, question_time
from src.object_history.segmenter import Detection

WIDTH, HEIGHT, FPS, SECONDS = 320, 240, 5, 70
REST = (160, 170, 184, 188)
GREEN_A, GREEN_B, BLUE = (0, 255, 0), (40, 150, 40), (255, 0, 0)


def _person_a(t):
    if 5 <= t < 10:
        return -30 + (t - 5) / 5 * 165
    if 10 <= t < 12:
        return 135
    if 12 <= t < 17:
        return 135 + (t - 12) / 5 * 200
    return None


def _person_b(t):
    if 40 <= t < 45:
        return 330 - (t - 40) / 5 * 145
    if 45 <= t < 46:
        return 185
    if 46 <= t < 54:
        return 185 - (t - 46) / 8 * 250
    return None


def render(t, background):
    image = background.copy()
    a, b = _person_a(t), _person_b(t)
    obj = None
    if a is not None:
        cv2.rectangle(image, (int(a), 110), (int(a) + 30, 190), GREEN_A, -1)
        if t < 11:
            obj = (int(a) + 30, 160, int(a) + 54, 178)
    if 11 <= t < 46:
        obj = REST
    if b is not None:
        cv2.rectangle(image, (int(b), 110), (int(b) + 30, 190), GREEN_B, -1)
        if t >= 46:
            obj = (int(b) - 24, 150, int(b), 168)
    if obj is not None:
        cv2.rectangle(image, obj[:2], (obj[2] - 1, obj[3] - 1), BLUE, -1)
    return image


def make_video(path):
    tiles = (np.indices((HEIGHT, WIDTH)).sum(axis=0) // 16) % 2
    background = np.repeat((110 + 36 * tiles).astype(np.uint8)[:, :, None], 3, axis=2)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (WIDTH, HEIGHT))
    for index in range(FPS * SECONDS):
        writer.write(render(index / FPS, background))
    writer.release()


class ColorSegmenter:
    """Pure-colour blobs: blue for the object, green for people."""

    def encode(self, image):
        return image.astype(np.int16)

    @staticmethod
    def _masks(image, kind):
        b, g, r = image[..., 0], image[..., 1], image[..., 2]
        if kind == "person":
            return (g - np.maximum(b, r)) > 60
        return (b - np.maximum(g, r)) > 80

    def _blobs(self, image, kind):
        mask = self._masks(image, kind).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        blobs = []
        for label in range(1, count):
            x, y, w, h, area = stats[label]
            if area >= 20:
                blobs.append(((float(x), float(y), float(x + w), float(y + h)), labels == label))
        return blobs

    @staticmethod
    def _grid(mask, image_size, grid):
        shape = (max(1, round(image_size[0] * grid)), max(1, round(image_size[1] * grid)))
        return cv2.resize(mask.astype(np.uint8), shape, interpolation=cv2.INTER_NEAREST) > 0

    def detect(self, encoding, prompt, threshold, image_size, grid, duplicate_iou=0.8):
        kind = "person" if prompt == "person" else "object"
        return [Detection(box, 0.9, self._grid(mask, image_size, grid)) for box, mask in self._blobs(encoding, kind)]

    def start_track(self, encoding, boxes, image_size, grid):
        state, masks = [], []
        for box in boxes:
            best = None
            for kind in ("object", "person"):
                for blob_box, mask in self._blobs(encoding, kind):
                    overlap = box_iou(box, blob_box)
                    if best is None or overlap > best[0]:
                        best = (overlap, kind, blob_box, mask)
            if best is None or best[0] <= 0:
                state.append({"kind": "object", "box": tuple(box)})
                masks.append(np.zeros((round(image_size[1] * grid), round(image_size[0] * grid)), bool))
            else:
                state.append({"kind": best[1], "box": best[2]})
                masks.append(self._grid(best[3], image_size, grid))
        return state, np.stack(masks)

    def step_track(self, state, encoding, image_size, grid):
        results = []
        for track in state:
            blobs = self._blobs(encoding, track["kind"])
            empty = np.zeros((round(image_size[1] * grid), round(image_size[0] * grid)), bool)
            if not blobs:
                results.append((empty, None, -1.0))
                continue
            box, mask = min(blobs, key=lambda blob: np.hypot(
                (blob[0][0] + blob[0][2] - track["box"][0] - track["box"][2]) / 2,
                (blob[0][1] + blob[0][3] - track["box"][1] - track["box"][3]) / 2))
            if box_iou(box, track["box"]) <= 0 and np.hypot(box[0] - track["box"][0], box[1] - track["box"][1]) > 80:
                results.append((empty, None, -1.0))
                continue
            track["box"] = box
            results.append((self._grid(mask, image_size, grid), box, 0.9))
        return results


class GeometryAndParsingTests(unittest.TestCase):
    def test_rle_round_trip(self):
        rng = np.random.default_rng(0)
        for shape in [(5, 7), (1, 1), (12, 3)]:
            mask = rng.random(shape) > 0.5
            self.assertTrue(np.array_equal(rle_decode(rle_encode(mask), shape), mask))

    def test_format_time(self):
        self.assertEqual(format_time(65.25), "1:05.2")
        self.assertEqual(format_time(3723), "1:02:03.0")

    def test_question_time(self):
        self.assertEqual(question_time("who took it at 23:31?"), 23 * 60 + 31)
        self.assertEqual(question_time("around 23 minutes in"), 23 * 60)
        self.assertEqual(question_time("at 1:02:03"), 3723)
        self.assertIsNone(question_time("who took the laptop?"))

    def test_question_intent(self):
        self.assertEqual(question_intent("Who stole the bag?")["primary"], "took")
        self.assertEqual(question_intent("Who picked it up?")["primary"], "took")
        self.assertEqual(question_intent("Who took the laptop he left?")["primary"], "took")
        self.assertEqual(question_intent("Who left the laptop here?")["primary"], "left")
        self.assertEqual(question_intent("What happened to the laptop?")["primary"], "story")

    def test_identity_verdict(self):
        self.assertEqual(identity_verdict(None), "unknown")
        self.assertEqual(identity_verdict(0.9), "likely_same")
        self.assertEqual(identity_verdict(0.5), "likely_different")
        self.assertEqual(identity_verdict(0.7), "uncertain")


class ChangeGapTests(unittest.TestCase):
    def test_removal_gap_spans_hidden_frames(self):
        states = [0.2, 0.2, None, None, -0.2, -0.2]
        self.assertEqual(hf.change_gap(states, hf.REMOVAL, 0.02), (1, 4))

    def test_placement_gap(self):
        states = [-0.2, None, 0.01, 0.3, 0.3]
        self.assertEqual(hf.change_gap(states, hf.PLACEMENT, 0.02), (0, 3))

    def test_plausible_rejects_drift(self):
        config = hf.HandoffConfig()
        self.assertTrue(hf.plausible((0, 0, 10, 10), (0, 0, 10, 12), config))
        self.assertFalse(hf.plausible((0, 0, 40, 40), (0, 0, 10, 10), config))
        self.assertFalse(hf.plausible(None, (0, 0, 10, 10), config))


class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.object_history.pipeline import HistoryRequest, run_history

        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        video = root / "lobby.avi"
        make_video(video)
        cls.segmenter = ColorSegmenter()
        cls.make_request = staticmethod(lambda question, **extra: HistoryRequest(
            video=video, object_phrase="box", question=question, cache_dir=root / "cache", **extra))
        cls.ask = staticmethod(run_history)
        cls.result = run_history(cls.make_request("Who took the box?"), segmenter=cls.segmenter)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_finds_the_resting_object(self):
        summary = self.result["instance"]["summary"]
        self.assertLessEqual(box_iou(summary["box"], REST), 1.0)
        self.assertGreater(box_iou(summary["box"], REST), 0.7)
        self.assertTrue(10 <= summary["arrival"][1] <= 13, summary)
        self.assertTrue(44 <= summary["departure"][0] <= 47, summary)

    def test_names_both_people_and_the_exit(self):
        instance = self.result["instance"]
        placement, removal = instance["placement"], instance["removal"]
        self.assertEqual(placement["status"], "handler_found")
        self.assertEqual(removal["status"], "handler_found")
        self.assertTrue(removal["carried"])
        self.assertEqual(removal["follow"]["ending"], "left_view_left")
        self.assertNotEqual(instance["identity"]["verdict"], "likely_same")
        change = removal["change"]
        self.assertTrue(44.5 <= change[1] <= 47.5, change)
        self.assertIn("Person B", self.result["answer"])
        self.assertIn("left side", self.result["answer"])

    def test_writes_evidence_images(self):
        run_dir = Path(self.result["run_dir"])
        self.assertTrue((run_dir / "answer.json").is_file())
        images = [item["image"] for event in self.result["events"] for item in event["evidence"]]
        self.assertTrue(images)
        for name in images:
            self.assertTrue((run_dir / name).is_file(), name)

    def test_second_question_reuses_the_scan(self):
        result = self.ask(self.make_request("Who left the box?", instance=self.result["instance"]["id"]),
                          segmenter=self.segmenter)
        self.assertLess(result["timings"]["scan"], 2.0)
        self.assertEqual(result["instance"]["id"], self.result["instance"]["id"])

    def test_selection_by_box(self):
        x1, y1, x2, y2 = REST
        selection = (30.0, x1 / WIDTH, y1 / HEIGHT, x2 / WIDTH, y2 / HEIGHT)
        result = self.ask(self.make_request("What happened to it?", selection=selection), segmenter=self.segmenter)
        self.assertGreater(box_iou(result["instance"]["summary"]["box"], REST), 0.7)


if __name__ == "__main__":
    unittest.main()
