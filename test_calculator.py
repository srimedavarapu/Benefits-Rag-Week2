import csv
import unittest
from decimal import Decimal
from calculator import ROOT, REVIEWED, employer_match, employee_deferral, scenario_graph

class TestScenarios(unittest.TestCase):
    def setUp(self):
        self.docs = [dict(source=s+".md", id=s+"#1", year=2027,
                          text=(ROOT/"corpus"/(s+".md")).read_text().strip()) for s in REVIEWED]
        self.graph = scenario_graph(lambda q: {"selected": [{"chunk": c} for c in self.docs]})

    def run_case(self, **changes):
        values = dict(pay=80000, current=3, test=5, eligible=True)
        return self.graph.invoke(dict(kind="retirement", values=values | changes))["comparison"]

    def test_examples(self):
        with (ROOT/"employees.csv").open() as f:
            rows = list(csv.DictReader(f))
        expected = [(2400,3200),(2400,2400),(0,0),(4200,4800),(0,2700)]
        for r, pair in zip(rows, expected, strict=True):
            result = self.run_case(pay=r["eligible_pay"], current=r["current_deferral_pct"],
                                   test=r["test_deferral_pct"], eligible=r["match_eligible"]=="true")
            self.assertEqual(result[1][1:3], pair)
        self.assertEqual([r[3] for r in self.run_case()], [1600,800,2400])
        self.assertEqual(employer_match(80000,8),3200)
        self.assertEqual(employee_deferral(1000,3.125),Decimal("31.25"))

    def test_invalid(self):
        for bad in [-1,101,"NaN","Infinity",None]:
            with self.assertRaises(ValueError):
                self.run_case(current=bad)
        with self.assertRaises(ValueError):
            self.run_case(pay=-1)

    def test_evidence(self):
        self.docs[0]["text"] += "changed"
        with self.assertRaises(ValueError):
            self.run_case()
        self.docs.clear()
        with self.assertRaises(ValueError):
            self.run_case()

    def test_health(self):
        def compare(eligible, coverage="employee-only"):
            return self.graph.invoke(dict(kind="health", values=dict(eligible=eligible, coverage=coverage)))["comparison"]
        self.assertEqual([r[3] for r in compare(True)], [-1200,1500,0,600])
        self.assertEqual(compare(False)[-1][2],0)
        with self.assertRaises(ValueError):
            compare(True,"family")
