"""Questions about when somebody is in view, answered from tracked times."""
import unittest

from src.video_memory import presence
from src.video_memory.ask import parse_time_range, presence_kinds
from src.video_memory.people import stretches

SIZE = (1000, 500)


def seen(*spans):
    """Stretches of one person from (first second, last second, x at the start, x at the end)."""
    track = [[float(t), x, 100.0, x + 60.0, 300.0, 0.9] for a, b, x0, x1 in spans for t in range(a, b + 1)
             for x in [x0 + (x1 - x0) * (t - a) / max(1, b - a)]]
    return stretches([{"track": track}], SIZE)


def say(kind, found, window=(0.0, 600.0), **more):
    return presence.answer([kind], found, 600.0, window, **more)


class QuestionTests(unittest.TestCase):
    def kinds(self, question):
        return presence_kinds(question, parse_time_range(question, 1800))[0]

    def test_questions_about_presence(self):
        for question, kinds in {
            "When does the man in the black cap leave?": ["leave"],
            "When does he leave and does he come back?": ["leave", "back"],
            "When did the woman in the blue top first appear?": ["come"],
            "When was the man in the red shirt last seen?": ["last"],
            "How many times does the woman in blue leave?": ["count_leave"],
            "How often is he in view?": ["count"],
            "How long is she gone?": ["away"],
            "How long is the man with the backpack there?": ["long"],
            "Is the man in the black cap there at 12:30?": ["present"],
            "When is the man in view?": ["all"],
            "Does he leave in the first 5 minutes?": ["leave"],
        }.items():
            self.assertEqual(self.kinds(question), kinds, question)

    def test_other_questions_are_left_alone(self):
        for question in ("When does he sit down?", "How many times does he sit down?", "What does the woman do?",
                         "What does he do when he comes back?", "When does the man leave the bag?",
                         "Is the kid wearing shoes?", "What does he do? Give me timestamps", "Where does he go?",
                         "How long does he talk on the phone?"):
            self.assertEqual(self.kinds(question), [], question)


class AnswerTests(unittest.TestCase):
    def test_leaving_at_the_edge_and_coming_back(self):
        found = seen((10, 60, 0, 940), (200, 300, 940, 500))
        said, facts, moments = say("leave", found)
        self.assertIn("They left at the right edge of the picture at 1:00 and they came back in from the right edge", said)
        self.assertIn("I lost sight of them at 5:00 and did not see them again", said)
        self.assertEqual((len(facts), moments), (2, [60.0, 300.0]))
        self.assertTrue(say("back", found, yes_no=True)[0].startswith("Yes. They left at the right edge"))
        self.assertIn("2 minutes and 20 seconds", say("away", found)[0])
        self.assertEqual(say("count", found)[0], "They were in view twice.")

    def test_losing_sight_is_not_a_certain_yes(self):
        found = seen((10, 60, 500, 500))
        self.assertTrue(say("leave", found, yes_no=True)[0].startswith("Probably. I lost sight of them at 1:00"))
        self.assertTrue(say("back", found, yes_no=True)[0].startswith("No. I did not see them come back."))

    def test_staying_until_the_end(self):
        found = seen((0, 600, 500, 500))
        self.assertTrue(say("leave", found, yes_no=True)[0].startswith("No. They did not go out of view"))
        self.assertEqual(say("come", found)[0], "They were already in view when the video starts.")

    def test_hidden_on_a_seat_is_not_leaving(self):
        found = seen((10, 100, 500, 500), (125, 300, 505, 505))
        said, facts, _ = say("count", found)
        self.assertIn("once", said)
        self.assertIn("one gap of at most 25 seconds", facts[0])
        self.assertTrue(say("present", found, at=112.0)[0].startswith("Probably"))

    def test_walking_away_and_returning_to_the_same_spot_is_leaving(self):
        self.assertEqual(len(presence.visits(seen((10, 30, 100, 600), (70, 90, 600, 100)))), 2)

    def test_one_step_from_the_edge_is_leaving(self):
        found = seen((10, 14, 900, 160))  # 185 px a second: at 0:15 this person would be outside
        self.assertIn("I lost sight of them", say("leave", found)[0])
        self.assertIn("left at the left edge of the picture at 0:14", say("leave", found, width=1000)[0])
        self.assertIsNone(presence.visits(seen((10, 60, 160, 160)), 1000)[0]["leaves"])

    def test_somewhere_else_is_another_visit(self):
        self.assertEqual(len(presence.visits(seen((10, 100, 200, 200), (111, 300, 700, 700)))), 2)

    def test_only_the_asked_time_counts(self):
        found = seen((10, 60, 0, 940), (200, 300, 940, 500))
        self.assertIn("did not go out of view between 3:20 and 4:00", say("leave", found, (200.0, 240.0))[0])
        self.assertEqual(say("come", found, (100.0, 150.0))[0], "I did not see them between 1:40 and 2:30.")
        self.assertTrue(say("present", found, (90.0, 150.0), at=120.0)[0].startswith("No, I did not see them at 2:00."))


if __name__ == "__main__":
    unittest.main()
