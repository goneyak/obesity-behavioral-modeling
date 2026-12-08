"""Descriptive KMedoids audit. Preserve the baseline model and feature geometry."""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn_extra.cluster import KMedoids

from scripts.data_audit import read_dataset, TARGET, LABELS
from scripts.prediction_preprocessing import encode, FEATURES, CONTINUOUS

KS = tuple(range(4, 11))
SEED = 42
SUMMARY_COLUMNS = ["Age", "BMI", "FCVC", "NCP", "CH2O", "FAF", "TUE"]


def prepare_clustering(path):
    data = read_dataset(Path(path))
    raw = pd.DataFrame(data.rows)
    X = encode(data.rows)
    # Whole-cohort scaling is descriptive only; never used for prediction.
    scaler = StandardScaler()
    X[CONTINUOUS] = scaler.fit_transform(X[CONTINUOUS])
    processed = X.assign(**{TARGET: raw[TARGET], "row_id": raw["row_id"]})
    return data.sha256, raw, processed, scaler


def attach_clusters(raw, assignments):
    """One-to-one identity join; reject missing, duplicate or extra identities."""
    if set(assignments.columns) != {"row_id", "cluster"}:
        raise ValueError("Unexpected assignment schema")
    for frame in (raw, assignments):
        if frame["row_id"].isna().any() or not frame["row_id"].is_unique:
            raise ValueError("Invalid row identities")
    if set(raw["row_id"]) != set(assignments["row_id"]):
        raise ValueError("Assignment/source identity mismatch")
    if not pd.api.types.is_integer_dtype(assignments["cluster"]) or (assignments["cluster"] < 0).any():
        raise ValueError("Invalid cluster labels")
    return raw.merge(assignments, on="row_id", how="left", validate="one_to_one", sort=False)


def fit_candidate(X, k, max_iter):
    model = KMedoids(n_clusters=k, metric="euclidean", method="alternate",
                    init="heuristic", random_state=SEED, max_iter=max_iter)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        labels = model.fit_predict(X)
    counts = np.bincount(labels, minlength=k)
    messages = [str(w.message) for w in caught]
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    valid = bool(converged and len(counts) == k and np.all(counts > 0)
                 and np.isfinite(model.inertia_))
    # Keep original sampled silhouette for model selection. Invalid fits
    # are recorded, not silently presented as valid k-cluster models.
    score = None
    if valid:
        try:
            score = float(silhouette_score(X, labels, sample_size=min(1000, len(X)), random_state=SEED))
        except ValueError as exc:
            messages.append(f"Sampled silhouette unavailable: {exc}")
            valid = False
        if score is not None and not np.isfinite(score):
            score = None
            valid = False
    record = {"k": k, "max_iter": max_iter, "n_iter": int(model.n_iter_),
              "cluster_counts": counts.tolist(), "inertia": float(model.inertia_) if np.isfinite(model.inertia_) else None,
              "converged_without_warning": converged, "valid": valid,
              "sampled_silhouette": score, "warnings": messages}
    return model, labels, record


def fit_clustering(processed):
    X = processed[FEATURES].to_numpy(dtype=float)
    if len(X) <= max(KS) or not np.isfinite(X).all():
        raise ValueError("Invalid clustering matrix")
    candidates = [fit_candidate(X, k, 300) for k in KS]
    eligible = [item for item in candidates if item[2]["valid"]]
    if not eligible:
        raise ValueError("No valid KMedoids candidate")
    selected = max(eligible, key=lambda item: item[2]["sampled_silhouette"])
    best_k = selected[2]["k"]
    model, labels, final = fit_candidate(X, best_k, 500)
    if not final["valid"]:
        raise ValueError("Final KMedoids refit is not valid")
    final["full_cohort_silhouette"] = float(silhouette_score(X, labels))
    final["selection_refit_ari"] = float(adjusted_rand_score(selected[1], labels))
    report = {"selection": [item[2] for item in candidates], "best_k": best_k,
              "final": final, "feature_names": FEATURES,
              "limitations": [
                  "In-sample descriptive clustering; no external validation.",
                  "Legacy nominal transport coding and Euclidean geometry preserved.",
                  "Selection/refit ARI is a consistency check, not resampling stability.",
                  "Questionnaire values are encoded scores, not verified physical units.",
              ]}
    return model, labels, report


def summarize(raw, assignments, source_sha256):
    joined = attach_clusters(raw, assignments)
    joined["BMI"] = joined["Weight"] / joined["Height"] ** 2
    summaries = []
    for cluster, subset in joined.groupby("cluster", sort=True):
        means = subset[SUMMARY_COLUMNS].mean()
        label_counts = subset[TARGET].value_counts().reindex(LABELS, fill_value=0)
        # Historical dominant label rule retained (tie behavior follows
        # source-row order); expose ties rather than imply a single phenotype.
        dominant = subset[TARGET].value_counts().index[0]
        ties = sorted(label_counts[label_counts == label_counts.max()].index.tolist())
        family = float((subset["family_history_with_overweight"] == "yes").mean() * 100)
        minors = int((subset["Age"] < 18).sum())
        text = (
            f"Descriptive cluster {cluster} (n={len(subset)}, minors={minors}): "
            f"mean age {means['Age']:.2f}, mean BMI {means['BMI']:.2f}, "
            f"FCVC score {means['FCVC']:.2f}, NCP value {means['NCP']:.2f}, "
            f"CH2O score {means['CH2O']:.2f}, FAF score {means['FAF']:.2f}, "
            f"TUE score {means['TUE']:.2f}, family history yes {family:.1f}%. "
            f"Most frequent recorded label: {dominant}. "
            "Aggregate observations, not individual patient information or causal factors."
        )
        summaries.append({
            "cluster": int(cluster), "n": len(subset), "dominant_label": dominant,
            "dominant_label_ties": ties, "label_counts": {k: int(v) for k, v in label_counts.items()},
            "minors": minors, "source_sha256": source_sha256,
            "means": {k: float(v) for k, v in means.items()},
            "family_history_yes_pct": family, "summary": text,
        })
    return joined, summaries


def run(source, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Run directory already exists: {output}")
    digest, raw, processed, scaler = prepare_clustering(source)
    model, labels, report = fit_clustering(processed)
    assignments = pd.DataFrame({"row_id": processed["row_id"], "cluster": labels})
    _, summaries = summarize(raw, assignments, digest)
    report["source_sha256"] = digest
    report["row_count"] = len(raw)
    report["cluster_summaries"] = summaries
    # All calculations before creating new output. No historical artifacts overwritten.
    report_json = json.dumps(report, indent=2, allow_nan=False) + "\n"
    summary_json = json.dumps(summaries, indent=2, allow_nan=False) + "\n"
    output.mkdir(parents=True, exist_ok=False)
    (output / "clustering_audit.json").write_text(report_json, encoding="utf-8")
    (output / "cluster_summaries.json").write_text(summary_json, encoding="utf-8")
    processed.assign(cluster=labels).to_csv(output / "obesity_with_clusters.csv", index=False)
    # Data-only fitted medoids and transform parameters; no executable pickle.
    from scripts.prediction_preprocessing import MAPS
    from scripts.runtime import write_json
    write_json(output / "cluster_model.json", {
        "schema_version": 1, "model": "KMedoids", "metric": "euclidean",
        "method": "alternate", "init": "heuristic", "seed": SEED,
        "features": FEATURES, "category_maps": MAPS, "continuous": CONTINUOUS,
        "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
        "n_clusters": report["best_k"], "source_sha256": digest,
        "medoid_row_ids": [processed.iloc[int(i)]["row_id"] for i in model.medoid_indices_],
        "cluster_centers": model.cluster_centers_.tolist(),
    })
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).resolve().parents[1] / "data/obesity.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.input, args.output_dir)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
