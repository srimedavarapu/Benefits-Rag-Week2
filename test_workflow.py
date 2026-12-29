import json
import unittest
from unittest.mock import Mock
from pathlib import Path

import requests
from workflow import build_graph

source = {"id": "R02_eligibility#1", "text": (Path(__file__).parent / "corpus/R02_eligibility.md").read_text()}
claim = dict(claim="Employer match eligibility begins after 90 days of service.",
             source_id=source["id"], quote="Employer match eligibility begins after 90 days of service.")


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.search = Mock(return_value={"selected": [{"chunk": source}]})
        self.post = Mock()
        self.model = "test/model"
        self.graph = build_graph(self.search, self.post, lambda: self.model)

    def ask(self, raw, question="When does the employer match begin?"):
        self.post.return_value = {"choices": [{"message": {"content": raw}}]}
        return self.graph.invoke({"question": question})

    def test_answer(self):
        result = self.ask(json.dumps({"claims": [claim]}))
        self.assertTrue(result["valid"])
        self.assertIn(source["id"], result["answer"])
        self.search.assert_called_once()
        self.assertEqual(json.loads(result["messages"][1]["content"])["sources"], [source])

    def test_reject_entire_answer(self):
        for bad in [None, {}, dict(claim, source_id="other"), dict(claim, quote="90"),
                    dict(claim, quote="Match starts immediately.")]:
            result = self.ask(json.dumps({"claims": [claim, bad]}))
            self.assertFalse(result["valid"])
            self.assertNotIn(source["id"], result["answer"])

    def test_malformed_and_empty(self):
        for raw in ["garbage", "null", "[]", '{"claims":[]}', '~~~json']:
            self.assertFalse(self.ask(raw)["valid"])

    def test_skip_generation(self):
        for q in ["What is the 2027 federal contribution limit?", "Recommend a fund",
                  "Change my benefit election"]:
            self.assertFalse(self.ask("", q)["valid"])
        self.model = "REPLACE_WITH_APPROVED_MODEL_SLUG"
        self.assertFalse(self.ask("")["valid"])
        self.post.assert_not_called()

    def test_unavailable(self):
        self.post.side_effect = requests.Timeout()
        self.assertFalse(self.ask("")["valid"])
