"""Close-ups of one person and the scoring of the short-action test. No model is loaded."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import eval_questions  # noqa: E402
from src.video_memory import actions  # noqa: E402


class CloseupTests(unittest.TestCase):
    def test_square_is_centred_and_larger_than_the_person(self):
        x, y, side = actions.window([[100, 100, 140, 200]] * 3)
        self.assertAlmostEqual(side, 150)
        self.assertAlmostEqual(x + side / 2, 120)
        self.assertAlmostEqual(y + side / 2, 150)

    def test_square_holds_a_person_who_walks(self):
        x, _, side = actions.window([[left, 0, left + 40, 100] for left in range(0, 400, 10)])
        self.assertLess(x, 40)
        self.assertGreater(x + side, 390)

    def test_outside_the_frame_is_black(self):
        picture = actions.cut(np.full((100, 100, 3), 255, np.uint8), (-50, 0, 100), 64)
        self.assertEqual(picture[:, :30].max(), 0)
        self.assertEqual(picture[:, 34:].min(), 255)

    def test_frames_are_around_the_moment_in_order(self):
        info = SimpleNamespace(width=1280, height=720, frame_at=lambda t: max(0, round(t * 30)))

        def frames(_, numbers, size):
            for n in numbers:
                yield n, np.full((720, 1280, 3), n, np.uint8)

        with mock.patch.object(actions.videos, "iter_frames", frames), \
                mock.patch.object(actions.videos, "processing_size", lambda *_: (1280, 720)):
            out = actions.closeups(info, [(3.0, [[3.0, 600, 300, 660, 450]])])
        self.assertEqual(out.shape, (1, actions.FRAMES, 3, actions.SIDE, actions.SIDE))
        seen = out[0, :, 0, 128, 128].astype(int)
        self.assertEqual(seen[0], 60)
        self.assertEqual(seen[actions.FRAMES // 2], 90)
        self.assertTrue((np.diff(seen) > 0).all())


class ActionScoreTests(unittest.TestCase):
    def test_a_frequent_action_does_not_dominate(self):
        correct = np.array([1.0] * 9 + [0.0])
        self.assertAlmostEqual(eval_questions.by_action(correct, np.array(["sits"] * 9 + ["picks"])), 50)

    def test_interval_is_drawn_over_cameras(self):
        values, names = np.array([1.0, 1.0, 0.0, 0.0]), np.array(["sits"] * 4)
        one = eval_questions.action_interval(values, names, np.array(["a"] * 4), draws=200)
        two = eval_questions.action_interval(values, names, np.array(["a", "a", "b", "b"]), draws=200)
        self.assertEqual(one, [50, 50, 50])
        self.assertEqual(two, [50, 0, 100])


if __name__ == "__main__":
    unittest.main()
