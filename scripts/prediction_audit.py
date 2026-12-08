"""Audited internal obesity-label classifier. No clinical risk interpretation."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import numbers
import warnings
from pathlib import Path

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning

from scripts.prediction_preprocessing import (
    prepare, grouped_splits, make_pipeline, encode, FEATURES, CONTINUOUS, MAPS,
)

SCHEMA_VERSION = 1
INTERPRETATION = "Uncalibrated internal classification score, not clinical risk."
SPLIT_CONFIG = {"outer_folds": 5, "inner_folds": 5, "random_state": 42,
                "holdout_fold": 0, "grouping": "exact_14_predictors"}


def row_ids(dataset, indices):
    return [dataset.rows[int(i)]["row_id"] for i in indices]


def fit_classifier(X, y):
    model = make_pipeline()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(X, y)
    return model


def fit_and_export(source):
    dataset, X, y, groups = prepare(source)
    train, test, cv = grouped_splits(X, y, groups)
    model = fit_classifier(X.iloc[train], y[train])
    artifact = export_model(model, dataset, train, test)
    # JSON round-trip inference must reproduce the actual fitted pipeline.
    restored = json.loads(json.dumps(artifact, allow_nan=False))
    rows = [dataset.rows[int(i)] for i in test]
    scores, labels = predict_rows(restored, rows)
    np.testing.assert_allclose(scores, model.predict_proba(X.iloc[test])[:, 1],
                               rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(labels, model.predict(X.iloc[test]))
    return artifact, model, dataset, X, y, train, test, cv


def export_model(model, dataset, train, test):
    scaler = model.named_steps["preprocess"].named_transformers_["continuous"]
    classifier = model.named_steps["classifier"]
    if list(classifier.classes_) != [0, 1]:
        raise ValueError("Unexpected classifier classes")
    artifact = {
        "schema_version": SCHEMA_VERSION,
        "model": "LogisticRegression",
        "sklearn_version": sklearn.__version__,
        "source_sha256": dataset.sha256,
        "features": list(FEATURES),
        "continuous": list(CONTINUOUS),
        "category_maps": MAPS,
        "classes": [0, 1],
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "coefficients": classifier.coef_[0].tolist(),
        "intercept": float(classifier.intercept_[0]),
        "training": {"max_iter": 2000, "class_weight": "balanced",
                     "random_state": 42, "n_iter": int(classifier.n_iter_[0])},
        "split": dict(SPLIT_CONFIG),
        "train_row_ids": row_ids(dataset, train),
        "test_row_ids": row_ids(dataset, test),
        "interpretation": INTERPRETATION,
    }
    validate_artifact(artifact, expected_source=dataset.sha256)
    return artifact


def _vector(value, n, name):
    if not isinstance(value, list) or len(value) != n or any(
        isinstance(x, bool) or not isinstance(x, numbers.Real) or not math.isfinite(x)
        for x in value
    ):
        raise ValueError(f"Invalid {name}")
    return np.asarray(value, dtype=float)


def validate_artifact(artifact, *, expected_source=None):
    if not isinstance(artifact, dict):
        raise ValueError("Invalid model artifact")
    if (type(artifact.get("schema_version")) is not int
            or artifact["schema_version"] != SCHEMA_VERSION
            or artifact.get("model") != "LogisticRegression"
            or artifact.get("features") != FEATURES
            or artifact.get("continuous") != CONTINUOUS
            or artifact.get("category_maps") != MAPS
            or artifact.get("classes") != [0, 1]
            or artifact.get("split") != SPLIT_CONFIG
            or artifact.get("interpretation") != INTERPRETATION):
        raise ValueError("Incompatible model contract")
    digest = artifact.get("source_sha256")
    if (not isinstance(digest, str) or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
            or (expected_source is not None and digest != expected_source)):
        raise ValueError("Source digest mismatch")
    mean = _vector(artifact.get("scaler_mean"), len(CONTINUOUS), "scaler mean")
    scale = _vector(artifact.get("scaler_scale"), len(CONTINUOUS), "scaler scale")
    if np.any(scale <= 0):
        raise ValueError("Nonpositive scaler scale")
    coef = _vector(artifact.get("coefficients"), len(FEATURES), "coefficients")
    intercept = _vector([artifact.get("intercept")], 1, "intercept")[0]
    sets = []
    for name in ("train_row_ids", "test_row_ids"):
        ids = artifact.get(name)
        if not isinstance(ids, list) or not ids:
            raise ValueError("Invalid split identities")
        if any(not isinstance(x, str) or not x.startswith(digest + ":")
               or not x[len(digest)+1:].isdigit()
               or int(x[len(digest)+1:]) < 1 for x in ids):
            raise ValueError("Invalid split identity")
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate split identity")
        sets.append(set(ids))
    if sets[0] & sets[1]:
        raise ValueError("Overlapping split identities")
    return mean, scale, coef, intercept


def predict_rows(artifact, rows):
    mean, scale, coef, intercept = validate_artifact(artifact)
    rows = list(rows)
    if not rows:
        raise ValueError("At least one row is required")
    if any(not isinstance(row, dict) or any(
        isinstance(row.get(c), (bool, np.bool_)) for c in CONTINUOUS
    ) for row in rows):
        raise ValueError("Invalid input record")
    X = encode(rows).to_numpy(dtype=float)
    # ColumnTransformer output order is fixed: categoricals, then continuous.
    X[:, -len(CONTINUOUS):] = (X[:, -len(CONTINUOUS):] - mean) / scale
    z = X @ coef + intercept
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite decision function")
    # Stable sigmoid; no clipping of the decision boundary.
    scores = np.empty_like(z)
    positive = z >= 0
    scores[positive] = 1 / (1 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    scores[~positive] = exp_z / (1 + exp_z)
    # sklearn's binary prediction uses strict positive decision score.
    labels = (z > 0).astype(int)
    return scores, labels


def predict_one(artifact, row):
    if not isinstance(row, dict) or set(row) != set(FEATURES):
        raise ValueError("Exactly the 14 model input fields are required")
    scores, labels = predict_rows(artifact, [row])
    return {"obese_label_score": float(scores[0]),
            "predicted_recorded_label": int(labels[0]),
            "interpretation": INTERPRETATION}


def save_artifact(artifact, output):
    validate_artifact(artifact)
    payload = json.dumps(artifact, indent=2, allow_nan=False) + "\n"
    with Path(output).open("x", encoding="utf-8") as file:
        file.write(payload)


def load_artifact(path, *, expected_source=None):
    # JSON is data only. Never deserialize an executable model pickle.
    artifact = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_artifact(artifact, expected_source=expected_source)
    return artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data/obesity.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    artifact, *_ = fit_and_export(args.input)
    save_artifact(artifact, args.output)
    print(json.dumps({"source_sha256": artifact["source_sha256"],
                      "artifact_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                      "train_rows": len(artifact["train_row_ids"]),
                      "test_rows": len(artifact["test_row_ids"]),
                      "roundtrip": "verified", "n_iter": artifact["training"]["n_iter"]}))


if __name__ == "__main__":
    main()
