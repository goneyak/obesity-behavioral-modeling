import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.prediction_audit import (
    fit_and_export, predict_rows, predict_one, save_artifact, load_artifact,
    validate_artifact, INTERPRETATION,
)
from scripts.prediction_preprocessing import FEATURES

ROOT = Path(__file__).resolve().parents[1]


class PredictionAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (cls.artifact, cls.model, cls.dataset, cls.X, cls.y,
         cls.train, cls.test, cls.cv) = fit_and_export(ROOT / "data/obesity.csv")

    def test_all_rows_match_fitted_pipeline(self):
        scores, labels = predict_rows(self.artifact, self.dataset.rows)
        np.testing.assert_allclose(scores, self.model.predict_proba(self.X)[:, 1],
                                   rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(labels, self.model.predict(self.X))
        self.assertTrue(((scores >= 0) & (scores <= 1)).all())

    def test_roundtrip_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "model.json"
            save_artifact(self.artifact, out)
            restored = load_artifact(out, expected_source=self.dataset.sha256)
            self.assertEqual(restored, self.artifact)
            original = out.read_bytes()
            with self.assertRaises(FileExistsError):
                save_artifact(self.artifact, out)
            self.assertEqual(out.read_bytes(), original)
            with self.assertRaises(ValueError):
                load_artifact(out, expected_source="0"*64)

    def test_invalid_artifact_rejected(self):
        changes = [
            {"features": FEATURES[::-1]}, {"classes": [1, 0]},
            {"scaler_scale": [0]*6}, {"coefficients": [float("nan")]*14},
            {"intercept": True}, {"schema_version": True},
            {"category_maps": {}}, {"source_sha256": "wrong"},
            {"test_row_ids": self.artifact["train_row_ids"][:1]},
        ]
        for change in changes:
            with self.subTest(change=list(change)):
                with self.assertRaises(ValueError):
                    validate_artifact({**self.artifact, **change})

    def test_strict_input_and_research_only_score(self):
        row = {k: self.dataset.rows[0][k] for k in FEATURES}
        result = predict_one(self.artifact, row)
        self.assertEqual(result["interpretation"], INTERPRETATION)
        self.assertEqual(set(result), {"obese_label_score", "predicted_recorded_label", "interpretation"})
        for bad in ({**row, "Weight": 60}, {**row, "Age": True},
                    {**row, "Age": float("inf")}, {**row, "MTRANS": "bad"},
                    {k: v for k, v in row.items() if k != "Age"}):
            with self.assertRaises(ValueError):
                predict_one(self.artifact, bad)

    def test_exact_zero_decision_matches_sklearn_tie(self):
        a = copy.deepcopy(self.artifact)
        a["coefficients"] = [0.0]*len(FEATURES)
        a["intercept"] = 0.0
        scores, labels = predict_rows(a, [self.dataset.rows[0]])
        self.assertEqual(float(scores[0]), 0.5)
        self.assertEqual(int(labels[0]), 0)


if __name__ == "__main__":
    unittest.main()
