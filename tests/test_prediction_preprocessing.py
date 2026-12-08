import unittest
from pathlib import Path

import numpy as np
from sklearn.model_selection import cross_validate

from scripts.prediction_preprocessing import (
    prepare, grouped_splits, make_pipeline, encode, CONTINUOUS, FEATURES, MAPS,
)

ROOT = Path(__file__).resolve().parents[1]


class PredictivePreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset, cls.X, cls.y, cls.groups = prepare(ROOT / "data/obesity.csv")
        cls.train, cls.test, cls.cv = grouped_splits(cls.X, cls.y, cls.groups)

    def test_original_feature_set_and_encoding(self):
        self.assertEqual(self.X.shape, (2111, 14))
        self.assertEqual(list(self.X.columns), FEATURES)
        self.assertEqual(MAPS["MTRANS"]["Automobile"], 4)
        self.assertEqual(len(set(self.groups)), 2082)
        self.assertEqual(int(self.y.sum()), 972)
        self.assertNotIn("Height", FEATURES)
        self.assertNotIn("Weight", FEATURES)

    def test_group_isolation_and_complete_holdout(self):
        self.assertEqual(len(self.train) + len(self.test), 2111)
        self.assertFalse(set(self.groups[self.train]) & set(self.groups[self.test]))
        for fit, val in self.cv:
            self.assertFalse(set(self.groups[self.train][fit]) & set(self.groups[self.train][val]))
            self.assertEqual(set(self.y[self.train][fit]), {0, 1})
            self.assertEqual(set(self.y[self.train][val]), {0, 1})
        other = grouped_splits(self.X, self.y, self.groups)
        np.testing.assert_array_equal(other[0], self.train)
        np.testing.assert_array_equal(other[1], self.test)

    def test_scaler_fits_only_training_and_cv_folds(self):
        X_train = self.X.iloc[self.train]
        y_train = self.y[self.train]
        model = make_pipeline().fit(X_train, y_train)
        scaler = model.named_steps["preprocess"].named_transformers_["continuous"]
        np.testing.assert_allclose(scaler.mean_, X_train[CONTINUOUS].mean())
        self.assertFalse(np.allclose(scaler.mean_, self.X[CONTINUOUS].mean()))
        results = cross_validate(make_pipeline(), X_train, y_train, cv=self.cv,
                                 scoring="roc_auc", return_estimator=True, error_score="raise")
        for (fit, _), fitted in zip(self.cv, results["estimator"]):
            fold_scaler = fitted.named_steps["preprocess"].named_transformers_["continuous"]
            np.testing.assert_allclose(fold_scaler.mean_, X_train.iloc[fit][CONTINUOUS].mean())
        self.assertTrue(np.isfinite(results["test_score"]).all())

    def test_inference_rejects_invalid_inputs(self):
        row = dict(self.dataset.rows[0])
        for feature, value in [("Age", float("nan")), ("MTRANS", "unknown"), ("FAF", 4)]:
            with self.subTest(feature=feature):
                with self.assertRaises(ValueError):
                    encode([{**row, feature: value}])

    def test_existing_model_hyperparameters(self):
        clf = make_pipeline().named_steps["classifier"]
        self.assertEqual(clf.class_weight, "balanced")
        self.assertEqual(clf.max_iter, 2000)
        self.assertEqual(clf.random_state, 42)


if __name__ == "__main__":
    unittest.main()
