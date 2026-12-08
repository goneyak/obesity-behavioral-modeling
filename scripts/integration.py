"""O11 offline end-to-end validation using real ML and nonsemantic RAG fixtures."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.data_audit import audit, read_dataset
from scripts.clustering_audit import run as run_clustering
from scripts.prediction_audit import fit_and_export, save_artifact, load_artifact
from scripts.ml_evaluation import audit as audit_ml
from scripts.rag_retrieval import build_corpus, build_index, load_index, retrieve
from scripts.generation_audit import run_batch, run_cluster, save_results
from scripts.llm_evaluation import audit_mock_batch, save_report
from scripts.runtime import load_cluster_summaries, write_json
from scripts.offline_fixture import FixtureEmbedder, FIXTURE_REVISION, fixture_spans

ROOT = Path(__file__).resolve().parents[1]
MODE = "structural_fixture"


def run(root, output):
    root, output = Path(root), Path(output)
    source = root / "data/obesity.csv"
    source_audit = audit(read_dataset(source))
    source_digest = source_audit["source_sha256"]
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "data_audit.json", source_audit)
    cluster = run_clustering(source, output / "clustering")
    profiles = load_cluster_summaries(output / "clustering", source)
    artifact, *_ = fit_and_export(source)
    prediction_path = output / "prediction_model_grouped.json"
    save_artifact(artifact, prediction_path)
    load_artifact(prediction_path, expected_source=source_digest)
    ml = audit_ml(source)
    write_json(output / "ml_evaluation.json", ml)
    assert cluster["source_sha256"] == ml["source_sha256"] == source_digest
    corpus = build_corpus(root / "data/guidelines", fixture_spans())
    model = FixtureEmbedder()
    index = output / "fixture-index"
    build_index(corpus, model, FIXTURE_REVISION, index, mode=MODE)
    manifest, vectors = load_index(index, corpus, FIXTURE_REVISION, mode=MODE)

    def search(query, k):
        return retrieve(query, k, manifest, vectors, model)

    # Inspect structural retrieval for every actual aggregate, independently of
    # mixed-age generation gating. These are NOT clinical relevance judgments.
    retrieval = [{"cluster": p["cluster"], "hits": search(p["summary"], 5)} for p in profiles]
    assert all(len(r["hits"]) == min(5, len(corpus["chunks"])) for r in retrieval)
    write_json(output / "retrieval_fixture_results.json", {"mode": MODE, "results": retrieval})
    results = run_batch(profiles, search)
    for result in results:
        result["embedding_mode"] = MODE
    save_results(results, output / "o08_mock_results.json")
    llm = audit_mock_batch(profiles, results)
    llm["embedding_mode"] = MODE
    save_report(llm, output / "o09_evaluation_status.json")
    assert not any(r["status"] == "error" for r in results)
    assert llm["eligible_count"] == 0 and llm["f1"] is None
    # Real clusters may all contain minors; separate artificial adult probe
    # ensures successful mock branch is exercised regardless of cluster mix.
    probe = {"cluster": 999, "n": 1, "minors": 0,
             "summary": "Synthetic structural test only", "source_sha256": source_digest}
    probe_result = run_cluster(probe, search)
    assert probe_result["status"] == "mock" and probe_result["items"]
    write_json(output / "synthetic_probe.json", {"mode": MODE, "result": probe_result})
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_digest
    inventory = {str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(output.rglob("*")) if p.is_file()}
    e3 = ml["experiments"][2]
    report = {"status": "offline_integration_passed",
              "source_sha256": source_digest, "row_count": source_audit["row_count"],
              "clustering": {"best_k": cluster["best_k"],
                             "counts": cluster["final"]["cluster_counts"],
                             "sampled_silhouette": cluster["final"]["sampled_silhouette"],
                             "full_cohort_silhouette": cluster["final"]["full_cohort_silhouette"],
                             "minors": [p["minors"] for p in profiles]},
              "prediction": {"holdout": e3["holdout"], "split": e3["split"],
                             "cv_mean_auc": e3["cv"]["mean_roc_auc"]},
              "retrieval": {"mode": MODE, "passages": len(corpus["chunks"]),
                            "actual_cluster_queries": len(retrieval)},
              "generation": {"mode": "mock_only", "counts": llm["excluded_status_counts"],
                             "synthetic_probe_status": probe_result["status"]},
              "llm_evaluation": {"eligible_count": llm["eligible_count"], "f1": None},
              "semantic_retrieval_evaluated": False, "real_llm_evaluated": False,
              "clinical_validity_assessed": False, "artifacts_sha256": inventory}
    write_json(output / "integration_report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print("O11_RESULT " + json.dumps(run(ROOT, args.output_dir), allow_nan=False))


if __name__ == "__main__":
    main()
