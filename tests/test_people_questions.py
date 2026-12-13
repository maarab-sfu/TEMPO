"""The programs behind the question test: the right answers, and the answers read from tracks."""
from pathlib import Path
import random
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from eval_questions import NEVER, chirla_lookup, interval, mcnemar  # noqa: E402
from make_questions import APART, VISITS, joined, other_times, stays, visit_range  # noqa: E402


class FakeTracks:
    visits = {1: [(0, 10), (30, 40), (70, 80)], 2: [(0, 5)]}

    def who(self, mark):
        return mark["who"]


def question(kind, options, *marks):
    return {"kind": kind, "options": options, "marks": [{"t": t, "who": who} for t, who in marks]}


class MakeQuestionsTest(unittest.TestCase):
    def test_short_gaps_do_not_split_a_stay(self):
        self.assertEqual(stays([1, 2, 150, 151, 400]), [(1, 151), (400, 400)])  # 148 frames < 5 s < 249 frames

    def test_visit_ranges(self):
        self.assertEqual([visit_range(n) for n in (1, 2, 3, 4, 6, 7, 30)], [0, 1, 1, 2, 2, 3, 3])

    def test_wrong_times_are_apart_and_on_the_asked_side(self):
        for before in range(4):
            times = other_times(random.Random(before), 150, [20, 148, 155, 260], 0, 300, 3, before)
            self.assertEqual(sum(t < 150 for t in times), before)
            every = sorted([150, *times])
            self.assertTrue(all(b - a >= APART for a, b in zip(every, every[1:])))

    def test_no_wrong_times_without_room(self):
        self.assertIsNone(other_times(random.Random(0), 5, [], 0, 300, 3, 1))

    def test_labels_with_the_same_boxes_are_one_person(self):
        samples = {"0.00": [["0:1", 0, 0, 10, 20], ["0:2", 0, 0, 10, 20], ["0:3", 50, 0, 60, 20]],
                   "1.00": [["0:2", 5, 0, 15, 20]]}
        same = joined(samples)
        self.assertEqual(same["0:1"], same["0:2"])
        self.assertNotEqual(same["0:1"], same["0:3"])


class LookupTest(unittest.TestCase):
    def test_leave_and_return(self):
        times = ["0:41", "0:10", "1:11", "2:00"]
        self.assertEqual(chirla_lookup(question("leave", times, (35, 1)), FakeTracks()), 0)
        back = ["0:31", NEVER, "1:11", "2:00"]
        self.assertEqual(chirla_lookup(question("return", back, (35, 1)), FakeTracks()), 2)
        self.assertEqual(chirla_lookup(question("return", back, (75, 1)), FakeTracks()), 1)

    def test_visits_same_and_not_tracked(self):
        names = [v[0] for v in VISITS]
        self.assertEqual(chirla_lookup(question("visits", names, (35, 1)), FakeTracks()), 1)
        self.assertEqual(chirla_lookup(question("same", ["Yes", "No"], (1, 1), (35, 1)), FakeTracks()), 0)
        self.assertEqual(chirla_lookup(question("same", ["Yes", "No"], (1, 2), (35, 1)), FakeTracks()), 1)
        self.assertIsNone(chirla_lookup(question("same", ["Yes", "No"], (1, None), (35, 1)), FakeTracks()))


class StatisticsTest(unittest.TestCase):
    def test_mcnemar_counts_only_disagreements(self):
        a = np.array([True] * 6 + [False] * 2 + [True] * 5)
        b = np.array([False] * 6 + [False] * 2 + [True] * 5)
        first, second, p = mcnemar(a, b)
        self.assertEqual((first, second), (6, 0))
        self.assertAlmostEqual(p, 2 / 64)

    def test_interval_resamples_whole_groups(self):
        mean, low, high = interval(np.array([1.0, 1, 0, 0]), np.array(["a", "a", "b", "b"]))
        self.assertEqual((mean, low, high), (50, 0, 100))


if __name__ == "__main__":
    unittest.main()
