import unittest
from evaluate import evaluate, ClauseRules
from train import train, predict


class TestRules(unittest.TestCase):
    def test_penalty(self):
        clause = ClauseRules().analyze_legal_clauses("Liability is unlimited.")[0]
        self.assertEqual(clause["risk_level"], "high")

    def test_recall(self):
        rows = [{"text": "Notice is required.", "labels": ["notice", "payment"]}]
        self.assertAlmostEqual(evaluate(rows)["f1"], 2 / 3)

    def test_baseline(self):
        model = train([{"text": "notice", "label": 1}, {"text": "other", "label": 0}])
        self.assertEqual(predict(model, "notice"), 1)
