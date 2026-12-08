"""Recompute legacy and corrected internal classification, never overwrite results."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, average_precision_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from scripts.prediction_preprocessing import prepare, grouped_splits, make_pipeline, CONTINUOUS, FEATURES


def metrics(y, labels, scores):
    return {
        "accuracy": float(accuracy_score(y, labels)),
        "balanced_accuracy": float(balanced_accuracy_score(y, labels)),
        "precision": float(precision_score(y, labels, zero_division=0)),
        "recall": float(recall_score(y, labels, zero_division=0)),
        "f1": float(f1_score(y, labels, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "confusion_matrix": confusion_matrix(y, labels, labels=[0, 1]).tolist(),
    }


def overlap(groups, train, test):
    shared = np.intersect1d(groups[train], groups[test])
    return {"shared_groups": len(shared),
            "train_rows_in_shared_groups": int(np.isin(groups[train], shared).sum()),
            "test_rows_in_shared_groups": int(np.isin(groups[test], shared).sum())}


def split_summary(y, groups, train, test):
    return {"train_n": len(train), "test_n": len(test),
            "train_positive": int(y[train].sum()), "test_positive": int(y[test].sum()),
            **overlap(groups, train, test)}


def legacy_model():
    return LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)


def fit(model, X, y):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(X, y)
    return model


def evaluate(name, factory, X, y, groups, train, test, cv):
    X_train, X_test = X.iloc[train], X.iloc[test]
    y_train, y_test = y[train], y[test]
    model = fit(factory(), X_train, y_train)
    assert list(model.classes_) == [0, 1]
    labels, scores = model.predict(X_test), model.predict_proba(X_test)[:, 1]
    folds = []
    for a, b in cv:
        cv_model = fit(factory(), X_train.iloc[a], y_train[a])
        fold = {"roc_auc": float(roc_auc_score(y_train[b], cv_model.predict_proba(X_train.iloc[b])[:, 1])),
                **split_summary(y, groups, train[a], train[b])}
        folds.append(fold)
    aucs = [f["roc_auc"] for f in folds]
    return {"name": name, "holdout": metrics(y_test, labels, scores),
            "split": split_summary(y, groups, train, test),
            "cv": {"folds": folds, "mean_roc_auc": float(np.mean(aucs)),
                   "sd_roc_auc": float(np.std(aucs, ddof=0))}}, scores


def audit(source):
    dataset, X, y, groups = prepare(source)
    assert list(X.columns) == FEATURES
    indices = np.arange(len(X))
    legacy_train, legacy_test = train_test_split(
        indices, test_size=0.2, random_state=42, stratify=y)
    random_cv = list(StratifiedKFold(n_splits=5, shuffle=False).split(
        X.iloc[legacy_train], y[legacy_train]))
    # Deliberately reproduce the historical leakage for comparison only.
    global_X = X.copy()
    global_X[CONTINUOUS] = StandardScaler().fit_transform(global_X[CONTINUOUS])
    e1, s1 = evaluate("E01_legacy_global_scaling", legacy_model, global_X, y, groups,
                      legacy_train, legacy_test, random_cv)
    e2, s2 = evaluate("E02_fold_local_scaling", make_pipeline, X, y, groups,
                      legacy_train, legacy_test, random_cv)
    train, test, cv = grouped_splits(X, y, groups)
    e3, _ = evaluate("E03_group_isolated", make_pipeline, X, y, groups, train, test, cv)
    # Same held-out groups as E03, no learned features; diagnostic comparator, not a replacement.
    e4, _ = evaluate("E04_majority_baseline", lambda: DummyClassifier(strategy="most_frequent"),
                     X, y, groups, train, test, cv)
    return {
        "source_sha256": dataset.sha256,
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "sklearn": sklearn.__version__},
        "rows": len(X), "features": FEATURES,
        "experiments": [e1, e2, e3, e4],
        "paired_scaling_effect": {
            "same_holdout": True,
            "roc_auc_delta_e02_minus_e01": e2["holdout"]["roc_auc"] - e1["holdout"]["roc_auc"],
            "accuracy_delta_e02_minus_e01": e2["holdout"]["accuracy"] - e1["holdout"]["accuracy"],
            "max_absolute_score_change": float(np.max(np.abs(s2 - s1))),
        },
        "group_split_comparison": {
            "same_holdout": False,
            "shared_test_rows": int(len(np.intersect1d(legacy_test, test))),
            "interpretation": "E02 and E03 use different test rows; differences cannot isolate duplicate leakage alone.",
        },
        "limitations": [
            "Internal cross-sectional label classification, not prospective risk.",
            "Exact predictor-group isolation cannot identify synthetic parent families.",
            "CV SD is descriptive, not a confidence interval; no independent external dataset.",
            "Class-weighted scores are uncalibrated; no clinical decision threshold.",
            "E01 deliberately reproduces invalid scaling; not a valid performance estimate.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).resolve().parents[1] / "data/obesity.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.input)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8") as f:
        f.write(payload)
    print("O06_RESULT " + json.dumps({
        "source_sha256": report["source_sha256"],
        "environment": report["environment"],
        "experiments": [{k: e[k] for k in ("name", "holdout", "split")} |
                        {"cv_mean_auc": e["cv"]["mean_roc_auc"], "cv_sd_auc": e["cv"]["sd_roc_auc"],
                         "cv_shared_groups": [f["shared_groups"] for f in e["cv"]["folds"]]}
                        for e in report["experiments"]],
        "paired_scaling_effect": report["paired_scaling_effect"],
        "group_split_comparison": report["group_split_comparison"],
        "report_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }, allow_nan=False))


if __name__ == "__main__":
    main()
