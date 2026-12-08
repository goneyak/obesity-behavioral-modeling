"""Execute all four canonical notebooks in isolated offline structural mode."""
import argparse
import json
import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from scripts.runtime import run_directory, load_cluster_summaries, write_json
from scripts.prediction_audit import load_artifact
from scripts.llm_evaluation import audit_mock_batch

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    args = p.parse_args()
    output = run_directory(ROOT, args.run_id)
    if any(output.iterdir()):
        raise FileExistsError("Use a fresh notebook run ID")
    os.environ["OBESITY_RUN_ID"] = args.run_id
    os.environ["OBESITY_RETRIEVAL_MODE"] = "structural_fixture"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    executed = []
    for path in sorted((ROOT / "code").glob("*.ipynb")):
        nb = nbformat.read(path, as_version=4)
        NotebookClient(nb, timeout=180, kernel_name="python3",
                       resources={"metadata": {"path": str(ROOT)}}).execute()
        # Keep source notebooks unchanged; outputs in isolated directory only.
        executed.append(path.name)
        print("NOTEBOOK_PASSED", path.name, flush=True)
    assert len(executed) == 4
    source = ROOT / "data/obesity.csv"
    profiles = load_cluster_summaries(output / "clustering", source)
    load_artifact(output / "prediction_model_grouped.json", expected_source=profiles[0]["source_sha256"])
    assert (output / "eda/processed_data.csv").is_file()
    manifest = json.loads((output / "fixture-index/manifest.json").read_text())
    assert manifest["embedding_mode"] == "structural_fixture"
    assert manifest["embedding_model"] == "hash-vector-fixture"
    results = json.loads((output / "o08_mock_results.json").read_text())
    report = json.loads((output / "o09_evaluation_status.json").read_text())
    assert report == {**audit_mock_batch(profiles, results), "embedding_mode": "structural_fixture"}
    assert not any(r["status"] == "error" for r in results)
    write_json(output / "notebook_smoke.json", {"executed": executed, "mode": "structural_fixture",
                                                "llm_evaluation": report})
    print("NOTEBOOK_SMOKE_PASSED", len(executed))


if __name__ == "__main__":
    main()
