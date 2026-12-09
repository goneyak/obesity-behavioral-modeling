"""Matched A/B/C/E retrieval structural experiment; no semantic metrics."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.prediction_preprocessing import FEATURES, CONTINUOUS, MAPS, encode
from scripts.data_audit import read_dataset
from scripts.runtime import load_cluster_summaries, write_json
from scripts.generation_audit import digest, validate_evidence
from scripts.rag_retrieval import build_index, load_index, retrieve
from scripts.offline_fixture import FixtureEmbedder, FIXTURE_REVISION, fixture_spans
from v2.profile import parse_profile
from v2.topics import query_contract
from v2.evidence import load_registry, build_engineering_corpus

ROOT = Path(__file__).resolve().parents[1]
MODE = "structural_fixture"
TOP_K = 5
ARMS = ("A", "B", "C", "E")
FROZEN_SOURCE = "b2fbeeba9ad5da5c2a53f8c7fff2cfaa23c76d9d96912085f1b82ca9738756df"


def load_legacy(directory, source):
    """Validate the source-bound V1.1 fitted export, not arbitrary pickles.

    Trusted local audit outputs only. No cryptographic authentication of
    independently supplied fitted parameters; verify medoids against raw rows.
    """
    directory = Path(directory)
    dataset = read_dataset(Path(source))
    if dataset.sha256 != FROZEN_SOURCE:
        raise ValueError("Not the frozen V1.1 source")
    summaries = load_cluster_summaries(directory, source)
    raw = (directory / "cluster_model.json").read_bytes()
    model = json.loads(raw)
    checks = {"schema_version": 1, "model": "KMedoids", "metric": "euclidean",
              "method": "alternate", "init": "heuristic", "seed": 42,
              "features": FEATURES, "continuous": CONTINUOUS, "category_maps": MAPS,
              "source_sha256": dataset.sha256, "n_clusters": len(summaries)}
    if any(model.get(k) != v for k, v in checks.items()):
        raise ValueError("Legacy transform identity mismatch")
    if sorted(s["cluster"] for s in summaries) != list(range(len(summaries))):
        raise ValueError("Legacy cluster IDs not aligned")
    mean = np.asarray(model["scaler_mean"], dtype=float)
    scale = np.asarray(model["scaler_scale"], dtype=float)
    centers = np.asarray(model["cluster_centers"], dtype=float)
    ids = model["medoid_row_ids"]
    if (mean.shape != (len(CONTINUOUS),) or scale.shape != mean.shape
            or centers.shape != (len(summaries), len(FEATURES))
            or not np.isfinite(mean).all() or not np.isfinite(scale).all()
            or not np.isfinite(centers).all() or not (scale > 0).all()
            or not isinstance(ids, list) or len(ids) != len(summaries)
            or len(set(ids)) != len(ids)):
        raise ValueError("Invalid legacy transform")
    data = encode(dataset.rows)
    values = data[CONTINUOUS].to_numpy()
    np.testing.assert_allclose(mean, values.mean(axis=0), atol=1e-10, rtol=1e-10)
    expected_scale = values.std(axis=0)
    expected_scale[expected_scale == 0] = 1
    np.testing.assert_allclose(scale, expected_scale, atol=1e-10, rtol=1e-10)
    rows = {r["row_id"]: r for r in dataset.rows}
    if any(i not in rows for i in ids):
        raise ValueError("Unknown medoid row")
    frame = encode([rows[i] for i in ids])
    frame[CONTINUOUS] = (frame[CONTINUOUS] - mean) / scale
    np.testing.assert_allclose(centers, frame[FEATURES].to_numpy(), atol=1e-10, rtol=1e-10)
    return {"model_sha256": hashlib.sha256(raw).hexdigest(),
            "summary_sha256": digest(summaries),
            "source_sha256": dataset.sha256,
            "mean": mean, "scale": scale, "centers": centers,
            "summaries": {s["cluster"]: s for s in summaries}}


def legacy_query(profile, legacy):
    if profile.age_scope != "adult":
        return None, None, "not_adult"
    if not profile.legacy_complete:
        return None, None, "incomplete_legacy_inputs"
    if profile.age_outside_legacy_observed_range:
        return None, None, "outside_legacy_observed_age_range"
    frame = encode([profile.legacy_inputs()])
    frame[CONTINUOUS] = (frame[CONTINUOUS] - legacy["mean"]) / legacy["scale"]
    vector = frame[FEATURES].to_numpy()[0]
    distances = np.linalg.norm(legacy["centers"] - vector, axis=1)
    # argmin chooses the lowest medoid index in an exact tie.
    key = int(np.argmin(distances))
    return legacy["summaries"][key]["summary"], key, None


def retrieve_cases(records, legacy, snapshot, manifest, vectors):
    # This implementation deliberately cannot evaluate an approved clinical
    # corpus or real semantic model. A future implementation must be reviewed.
    corpus = snapshot["corpus"]
    if (snapshot["clinical_corpus_approved"] is not False
            or snapshot["semantic_evaluation_approved"] is not False
            or snapshot["corpus_sha256"] != digest(corpus)
            or manifest.get("embedding_mode") != MODE
            or manifest.get("embedding_model") != "hash-vector-fixture"
            or manifest.get("embedding_revision") != FIXTURE_REVISION
            or any(manifest.get(k) != corpus.get(k) for k in
                   ("schema_version", "window", "stride", "sources", "chunks"))):
        raise ValueError("Only matched structural fixture retrieval is supported")
    annotations = {a["chunk_id"]: a for a in snapshot["annotations"]}
    if (len(annotations) != len(snapshot["annotations"])
            or set(annotations) != {c["chunk_id"] for c in corpus["chunks"]}
            or any(a["allowed_use"] != "engineering_only" for a in annotations.values())):
        raise ValueError("Evidence annotation mismatch")
    profiles = [parse_profile(r) for r in records]
    if not profiles or len({p.case_id for p in profiles}) != len(profiles):
        raise ValueError("Empty or duplicate case batch")
    model = FixtureEmbedder()
    results = []
    for p in profiles:
        contract = query_contract(p)
        queries = contract["queries"]
        query_b, cluster, reason = legacy_query(p, legacy)
        queries["B"] = query_b
        runs = {}
        for arm in ARMS:
            q = queries[arm]
            if q is None:
                runs[arm] = {"status": "excluded", "reason": reason, "query": None,
                             "query_sha256": None, "query_chars": None, "hits": []}
                continue
            hits = retrieve(q, TOP_K, manifest, vectors, model)
            validate_evidence(hits)
            runs[arm] = {"status": "retrieved_fixture", "reason": None, "query": q,
                         "query_sha256": hashlib.sha256(q.encode()).hexdigest(),
                         "query_chars": len(q),
                         "hits": [{**h, "annotation": annotations[h["chunk_id"]]} for h in hits]}
        results.append({"case_id": p.case_id, "family_id": p.family_id,
                        "profile_sha256": digest(p.as_dict()), "age_scope": p.age_scope,
                        "legacy_cluster": cluster, "arms": runs,
                        "candidate_for_primary_comparison": contract["candidate_for_complete_adult_comparison"],
                        "evaluation_eligible": False})
    return results


def run(root, output, legacy_dir):
    root, output, legacy_dir = Path(root), Path(output), Path(legacy_dir)
    registry = load_registry(root / "v2/evidence/source_registry.json")
    snapshot = build_engineering_corpus(root, registry, fixture_spans())
    records = json.loads((root / "v2/fixtures/development.json").read_text(encoding="utf-8"))
    legacy = load_legacy(legacy_dir, root / "data/obesity.csv")
    output.mkdir(parents=True, exist_ok=False)
    model = FixtureEmbedder()
    index = output / "fixture-index"
    build_index(snapshot["corpus"], model, FIXTURE_REVISION, index, mode=MODE)
    manifest, vectors = load_index(index, snapshot["corpus"], FIXTURE_REVISION, mode=MODE)
    results = retrieve_cases(records, legacy, snapshot, manifest, vectors)
    report = {
        "status": "structural_retrieval_only",
        "case_split": "development_only",
        "case_count": len(results),
        "case_set_sha256": digest(records),
        "registry_sha256": snapshot["registry_sha256"],
        "corpus_sha256": snapshot["corpus_sha256"],
        "annotations_sha256": digest(snapshot["annotations"]),
        "legacy_model_sha256": legacy["model_sha256"],
        "legacy_summary_sha256": legacy["summary_sha256"],
        "legacy_source_sha256": legacy["source_sha256"],
        "embedding_mode": MODE, "embedding_revision": FIXTURE_REVISION,
        "embedding_model": manifest["embedding_model"], "index_sha256": manifest["vectors_sha256"],
        "top_k": TOP_K, "passage_count": len(snapshot["corpus"]["chunks"]),
        "arm_counts": {arm: {
            "retrieved_fixture": sum(r["arms"][arm]["status"] == "retrieved_fixture" for r in results),
            "excluded": sum(r["arms"][arm]["status"] == "excluded" for r in results)}
            for arm in ARMS},
        "evaluation_eligible_count": 0,
        "semantic_metrics": {"ndcg_at_5": None, "recall_at_5": None, "mrr": None, "precision_at_5": None},
        "limitations": ["Nonsemantic hash vectors; no relevance interpretation.",
                        "Existing unverified text; no clinical output.",
                        "Development cases only; no independent held-out judgments.",
                        "Long C/E queries may exceed real MiniLM token limits; truncation audit required."],
        "results": results,
    }
    write_json(output / "matched_retrieval.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--legacy-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    report = run(ROOT, args.output_dir, args.legacy_dir)
    print("P04_RESULT " + json.dumps({k: v for k, v in report.items() if k != "results"}, allow_nan=False))


if __name__ == "__main__":
    main()
