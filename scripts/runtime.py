"""Shared local run-directory and source identity checks."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


def run_directory(root, run_id=None):
    root = Path(root).resolve()
    if not (root / "scripts/data_audit.py").is_file():
        raise ValueError("Not the repository root")
    name = os.environ.get("OBESITY_RUN_ID", "default") if run_id is None else run_id
    if not isinstance(name, str) or not RUN_ID.fullmatch(name):
        raise ValueError("Invalid run ID")
    path = root / "artifacts"
    for part in ("", "runs", name):
        if part:
            path = path / part
        if path.is_symlink():
            raise ValueError("Symlinked run path is not allowed")
        path.mkdir(exist_ok=True)
        if not path.is_dir():
            raise ValueError("Invalid run directory")
    return path


def write_json(path, value):
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with Path(path).open("x", encoding="utf-8") as file:
        file.write(payload)


def load_cluster_summaries(directory, source):
    """Bind saved summaries to their report and the current input bytes."""
    from scripts.generation_audit import validate_profile
    directory = Path(directory)
    source_hash = hashlib.sha256(Path(source).read_bytes()).hexdigest()
    report = json.loads((directory / "clustering_audit.json").read_text(encoding="utf-8"))
    summaries = json.loads((directory / "cluster_summaries.json").read_text(encoding="utf-8"))
    if (not isinstance(summaries, list) or not summaries
            or report.get("source_sha256") != source_hash
            or report.get("cluster_summaries") != summaries):
        raise ValueError("Stale or inconsistent clustering artifacts")
    for profile in summaries:
        validate_profile(profile)
        if profile["source_sha256"] != source_hash:
            raise ValueError("Cluster source mismatch")
    if (len({p["cluster"] for p in summaries}) != len(summaries)
            or len(summaries) != report.get("best_k")
            or sum(p["n"] for p in summaries) != report.get("row_count")):
        raise ValueError("Cluster count mismatch")
    return summaries
