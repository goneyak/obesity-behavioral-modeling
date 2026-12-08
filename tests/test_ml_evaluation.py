import unittest
from pathlib import Path

from scripts.ml_evaluation import audit, metrics

ROOT = Path(__file__).resolve().parents[1]


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = audit(ROOT / "data/obesity.csv")
        cls.e1, cls.e2, cls.e3, cls.e4 = cls.report["experiments"]

    def test_paired_scaling_and_legacy_split(self):
        self.assertEqual(self.e1["split"], self.e2["split"])
        self.assertEqual(self.e1["split"]["test_n"], 423)
        self.assertTrue(self.report["paired_scaling_effect"]["same_holdout"])
        self.assertEqual(self.e1["cv"]["folds"][0]["test_n"], self.e2["cv"]["folds"][0]["test_n"])
        self.assertGreater(self.e1["split"]["shared_groups"], 0)

    def test_group_isolation_and_matched_comparator(self):
        self.assertEqual(self.e3["split"], self.e4["split"])
        self.assertEqual(self.e3["split"]["shared_groups"], 0)
        self.assertTrue(all(f["shared_groups"] == 0 for f in self.e3["cv"]["folds"]))
        self.assertEqual(self.e3["split"]["train_n"] + self.e3["split"]["test_n"], 2111)
        self.assertEqual(self.e4["holdout"]["roc_auc"], 0.5)
        self.assertEqual(self.e4["holdout"]["balanced_accuracy"], 0.5)
        self.assertFalse(self.report["group_split_comparison"]["same_holdout"])

    def test_metrics_and_confusion_matrix(self):
        for e in self.report["experiments"]:
            m = e["holdout"]
            self.assertEqual(sum(map(sum, m["confusion_matrix"])), e["split"]["test_n"])
            for key, value in m.items():
                if key != "confusion_matrix":
                    self.assertGreaterEqual(value, 0)
                    self.assertLessEqual(value, 1)
            self.assertEqual(len(e["cv"]["folds"]), 5)
        result = metrics([0, 0, 1, 1], [0, 1, 0, 1], [0.1, 0.8, 0.4, 0.9])
        self.assertEqual(result["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["roc_auc"], 0.75)


if __name__ == "__main__":
    unittest.main()
