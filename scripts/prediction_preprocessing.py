"""O03: fixed historical encoding; group-isolated predictive scaling."""
from pathlib import Path
import math

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from scripts.data_audit import CATEGORIES, OBESE_LABELS, SCORE_BOUNDS, read_dataset, feature_key

CATEGORICAL = ["Gender", "CALC", "FAVC", "SCC", "SMOKE",
               "family_history_with_overweight", "CAEC", "MTRANS"]
CONTINUOUS = ["Age", "FCVC", "NCP", "CH2O", "FAF", "TUE"]
FEATURES = CATEGORICAL + CONTINUOUS
# Preserve baseline coding (including nominal MTRANS) pending methodology review.
MAPS = {c: {v: i for i, v in enumerate(CATEGORIES[c])} for c in CATEGORICAL}
MAPS["MTRANS"] = {v: i for i, v in enumerate(
    ["Bike", "Walking", "Public_Transportation", "Motorbike", "Automobile"])}


def encode(rows):
    """Fixed, data-independent encoding; no learned statistics."""
    result = []
    for row in rows:
        encoded = {}
        for c in CATEGORICAL:
            if row.get(c) not in MAPS[c]:
                raise ValueError(f"Missing or invalid category: {c}")
            encoded[c] = MAPS[c][row[c]]
        for c in CONTINUOUS:
            try:
                value = float(row[c])
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"Missing or invalid numeric feature: {c}") from None
            if not math.isfinite(value) or (c == "Age" and value <= 0):
                raise ValueError(f"Invalid numeric feature: {c}")
            if c in SCORE_BOUNDS and not SCORE_BOUNDS[c][0] <= value <= SCORE_BOUNDS[c][1]:
                raise ValueError(f"Outside encoded domain: {c}")
            encoded[c] = value
        result.append(encoded)
    return pd.DataFrame(result, columns=FEATURES)


def prepare(path):
    dataset = read_dataset(Path(path))
    X = encode(dataset.rows)
    y = np.array([int(r["NObeyesdad"] in OBESE_LABELS) for r in dataset.rows])
    group_ids = {}
    groups = np.array([group_ids.setdefault(feature_key(r), len(group_ids)) for r in dataset.rows])
    return dataset, X, y, groups


def assert_partition(train, test, y, groups):
    if set(train).intersection(test) or set(groups[train]).intersection(groups[test]):
        raise ValueError("Duplicate predictor group crosses partition")
    if len(set(y[train])) != 2 or len(set(y[test])) != 2:
        raise ValueError("Both classes required in each partition")


def grouped_splits(X, y, groups):
    # Approximate 80/20 holdout via the first deterministic stratified group fold.
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train, test = next(outer.split(X, y, groups))
    assert_partition(train, test, y, groups)
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    cv = list(inner.split(X.iloc[train], y[train], groups[train]))
    for fit, val in cv:
        assert_partition(fit, val, y[train], groups[train])
    return train, test, cv


def make_pipeline():
    # ColumnTransformer outputs categorical columns first, then continuous,
    # matching the original LR coefficient order.
    transform = ColumnTransformer([
        ("categorical", "passthrough", CATEGORICAL),
        ("continuous", StandardScaler(), CONTINUOUS),
    ], remainder="drop")
    return Pipeline([("preprocess", transform), ("classifier",
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42))])
