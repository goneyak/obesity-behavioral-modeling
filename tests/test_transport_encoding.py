import unittest
from pathlib import Path

import numpy as np
from scripts.prediction_preprocessing import prepare, grouped_splits, make_pipeline, MAPS
from scripts.transport_encoding import audit, make_nominal_pipeline

ROOT = Path(__file__).resolve().parents[1]


class TransportEncodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset, cls.X, cls.y, cls.groups = prepare(ROOT / "data/obesity.csv")
        cls.train, cls.test, cls.cv = grouped_splits(cls.X, cls.y, cls.groups)
        cls.report = audit(ROOT / "data/obesity.csv")

    def test_same_partitions_and_baseline(self):
        baseline, nominal = self.report["experiments"]
        self.assertTrue(self.report["same_holdout_and_cv_partitions"])
        self.assertEqual(baseline["split"], nominal["split"])
        self.assertEqual(baseline["split"]["test_n"], 411)
        self.assertEqual(baseline["split"]["shared_groups"], 0)
        self.assertAlmostEqual(baseline["holdout"]["roc_auc"], .879709, places=5)
        for a, b in zip(baseline["cv"]["folds"], nominal["cv"]["folds"]):
            self.assertEqual({k: v for k, v in a.items() if k != "roc_auc"},
                             {k: v for k, v in b.items() if k != "roc_auc"})
            self.assertEqual(a["shared_groups"], 0)
        for name in ("roc_auc", "balanced_accuracy", "f1", "accuracy"):
            self.assertAlmostEqual(self.report["paired_delta_nominal_minus_ordinal"][name],
                                   nominal["holdout"][name] - baseline["holdout"][name])

    def test_only_transport_representation_changes(self):
        train = self.X.iloc[self.train]
        baseline = make_pipeline().fit(train, self.y[self.train])
        nominal = make_nominal_pipeline().fit(train, self.y[self.train])
        a = baseline.named_steps["preprocess"]
        b = nominal.named_steps["preprocess"]
        np.testing.assert_allclose(a.named_transformers_["continuous"].mean_,
                                   b.named_transformers_["continuous"].mean_)
        np.testing.assert_allclose(a.named_transformers_["continuous"].scale_,
                                   b.named_transformers_["continuous"].scale_)
        self.assertEqual(b.transform(train.iloc[:3]).shape[1], 18)
        probe = train.iloc[[0] * len(MAPS["MTRANS"])].copy()
        probe["MTRANS"] = sorted(MAPS["MTRANS"].values())
        indicators = b.named_transformers_["transport"].transform(probe[["MTRANS"]])
        np.testing.assert_array_equal(indicators, np.eye(5))
        self.assertEqual(baseline.named_steps["classifier"].get_params(),
                         nominal.named_steps["classifier"].get_params())
        bad = probe.copy()
        bad["MTRANS"] = 99
        with self.assertRaises(ValueError):
            b.transform(bad)


if __name__ == "__main__":
    unittest.main()
