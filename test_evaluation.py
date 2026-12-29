import unittest
from unittest.mock import Mock
from evaluation import calculator_checks, recall
from workflow import build_graph


class EvaluationTests(unittest.TestCase):
    def test_partial_recall(self):
        row = {"gold":["A","B"], "rankings":{"dense":["A#1","A#2"]}}
        self.assertEqual(recall(row,"dense"),0.5)
        row["gold"] = []
        self.assertIsNone(recall(row,"dense"))

    def test_actions(self):
        post = Mock()
        app = build_graph(lambda q: {"selected":[]},post,lambda: "example")
        for prompt in ("Switch me into the HDHP today.", "Please enroll me in dental.",
                       "Cancel my medical coverage"):
            result = app.invoke({"question":prompt})
            self.assertIn("HR Benefits",result["answer"])
            self.assertFalse(result["valid"])
            self.assertIn("Enrollment actions",result["reason"])
        post.assert_not_called()

    def test_scenarios(self):
        self.assertTrue(all(calculator_checks().values()))
