"""Paired sensitivity analysis: nominal MTRANS versus historical ordinal encoding.

No model promotion, calibration, new data or provider calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from scripts.ml_evaluation import evaluate
from scripts.prediction_preprocessing import (
    CATEGORICAL, CONTINUOUS, FEATURES, MAPS, grouped_splits, make_pipeline, prepare,
)

OTHER_CATEGORICAL = [c for c in CATEGORICAL if c != "MTRANS"]


def make_nominal_pipeline():
    # Fixed source-defined categories; no data-dependent category discovery.
    # Keep all indicators to avoid imposing a reference category with a
    # different regularization penalty. Only the transport representation changes.
    transform = ColumnTransformer([
        ("categorical", "passthrough", OTHER_CATEGORICAL),
        ("transport", OneHotEncoder(
            categories=[sorted(MAPS["MTRANS"].values())],
            handle_unknown="error", sparse_output=False,
        ), ["MTRANS"]),
        ("continuous", StandardScaler(), CONTINUOUS),
    ], remainder="drop")
    return Pipeline([
        ("preprocess", transform),
        ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
    ])


def digest_indices(indices):
    return hashlib.sha256(json.dumps([int(i) for i in indices], separators=(",", ":")).encode()).hexdigest()


def audit(source):
    dataset, X, y, groups = prepare(source)
    train, test, cv = grouped_splits(X, y, groups)
    baseline, baseline_scores = evaluate(
        "E03_ordinal_transport", make_pipeline, X, y, groups, train, test, cv)
    nominal, nominal_scores = evaluate(
        "E05_nominal_transport", make_nominal_pipeline, X, y, groups, train, test, cv)
    if baseline["split"] != nominal["split"] or any(
        a["shared_groups"] or b["shared_groups"]
        for a, b in zip(baseline["cv"]["folds"], nominal["cv"]["folds"])
    ) or baseline["split"]["shared_groups"]:
        raise ValueError("Partition mismatch or predictor-group overlap")
    return {
        "source_sha256": dataset.sha256,
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "sklearn": sklearn.__version__},
        "input_features": FEATURES,
        "same_holdout_and_cv_partitions": True,
        "train_indices_sha256": digest_indices(train),
        "test_indices_sha256": digest_indices(test),
        "cv_index_digests": [{"train": digest_indices(train[a]), "test": digest_indices(train[b])}
                             for a, b in cv],
        "experiments": [baseline, nominal],
        "paired_delta_nominal_minus_ordinal": {
            key: nominal["holdout"][key] - baseline["holdout"][key]
            for key in baseline["holdout"] if key != "confusion_matrix"
        } | {
            "cv_mean_roc_auc": nominal["cv"]["mean_roc_auc"] - baseline["cv"]["mean_roc_auc"],
            "max_absolute_score_change": float(np.max(np.abs(nominal_scores - baseline_scores))),
        },
        "scope": "Exploratory paired sensitivity analysis on the reused V1.1 internal split; no model selection or clinical validation.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).resolve().parents[1] / "data/obesity.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.input)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8") as file:
        file.write(payload)
    print("TRANSPORT_ENCODING_RESULT " + json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
