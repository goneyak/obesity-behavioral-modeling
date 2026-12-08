"""O09: audit the historical BERTScore comparison without claiming clinical quality.

Current mock-only outputs are explicitly ineligible. The historical comparison
against the top retrieved passage is retained for genuine archived outputs.
No model download, BERTScore invocation, or provider call is performed here.
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path

from scripts.generation_audit import (
    HISTORICAL_MODEL, digest, validate_evidence, validate_profile, validate_response,
)

METRIC_MODEL = "distilbert-base-uncased"
REFERENCE_KIND = "same_retriever_top_ranked_passage"
LIMITATION = (
    "Text similarity to retrieved context is not independent reference accuracy, "
    "claim support, clinical appropriateness or treatment effectiveness."
)


def audit_mock_batch(profiles, results):
    """Validate identity alignment and count states; never calculate BERTScore."""
    profiles, results = list(profiles), list(results)
    expected = {}
    for profile in profiles:
        validate_profile(profile)
        key = profile["cluster"]
        if key in expected:
            raise ValueError("Duplicate profile cluster")
        expected[key] = profile
    if not expected:
        raise ValueError("Empty profile batch")
    if len({p["source_sha256"] for p in expected.values()}) != 1:
        raise ValueError("Mixed profile sources")
    seen = set()
    statuses, reasons = Counter(), Counter()
    for result in results:
        if not isinstance(result, dict):
            raise ValueError("Invalid result")
        key = result.get("cluster")
        if type(key) is not int or key not in expected or key in seen:
            raise ValueError("Unknown or duplicate result cluster")
        profile = expected[key]
        seen.add(key)
        if (result.get("profile_sha256") != digest(profile)
                or result.get("source_sha256") != profile["source_sha256"]
                or result.get("historical_model") != HISTORICAL_MODEL
                or result.get("execution_mode") != "mock_only"):
            raise ValueError("Result identity or execution mode mismatch")
        status, reason = result.get("status"), result.get("reason")
        allowed = validate_evidence(result.get("retrieved"))
        items = result.get("items")
        prompt = result.get("prompt_sha256")
        if status in ("mock", "abstained"):
            validate_response({"status": status, "items": items}, allowed)
        elif status != "error" or items != []:
            raise ValueError("Invalid result state")
        if profile["minors"]:
            if (status, reason) != ("abstained", "contains_minors") or allowed or prompt is not None:
                raise ValueError("Invalid mixed-age gate result")
        elif (status, reason) in (("abstained", "no_evidence"), ("error", "retrieval_failed")):
            if allowed or prompt is not None:
                raise ValueError("Invalid no-evidence/error result")
        elif (status, reason) in (("mock", "fixture_only"),
                                  ("abstained", "mock_abstained"),
                                  ("error", "mock_response_failed")):
            if not allowed or not isinstance(prompt, str) or len(prompt) != 64 or any(
                c not in "0123456789abcdef" for c in prompt
            ):
                raise ValueError("Missing evidence or prompt identity")
        else:
            raise ValueError("Unexpected result status/reason")
        statuses[status] += 1
        reasons[reason] += 1
    if seen != set(expected):
        raise ValueError("Missing result clusters")
    return {
        "evaluation_status": "not_evaluated_no_real_generation",
        "metric": "BERTScore",
        "historical_model": METRIC_MODEL,
        "reference_kind": REFERENCE_KIND,
        "eligible_count": 0,
        "total_clusters": len(expected),
        "excluded_status_counts": dict(sorted(statuses.items())),
        "reason_counts": dict(sorted(reasons.items())),
        "precision": None, "recall": None, "f1": None,
        "limitation": LIMITATION,
        "clinical_validity": "not_assessed",
    }


def prepare_historical_pairs(records):
    """Pair genuine archived texts by cluster and saved evidence, not re-retrieval.

    This is a contract for future use with independently authenticated archives.
    execution_mode is a required declaration, not proof of genuine generation.
    Current mock artifacts fail this contract. No live execution is enabled.
    """
    pairs, seen = [], set()
    for record in records:
        if not isinstance(record, dict) or record.get("execution_mode") != "archived_real":
            raise ValueError("Only explicitly identified genuine archived output is eligible")
        key = record.get("cluster")
        if type(key) is not int or key < 0 or key in seen:
            raise ValueError("Invalid or duplicate cluster identity")
        seen.add(key)
        if record.get("generation_model") != HISTORICAL_MODEL:
            raise ValueError("Historical model mismatch")
        candidate = record.get("recommendation")
        if not isinstance(candidate, str) or not candidate.strip():
            raise ValueError("Missing archived recommendation")
        hits = record.get("retrieved")
        validate_evidence(hits)
        if not hits:
            raise ValueError("No saved retrieval reference")
        # Use the exact top passage of the original saved context, not
        # cluster-list position or a new search with a changed corpus.
        reference = hits[0]
        pairs.append({"cluster": key, "candidate": candidate,
                      "reference": reference["chunk"], "reference_chunk_id": reference["chunk_id"]})
    if not pairs:
        raise ValueError("No eligible archived records")
    return sorted(pairs, key=lambda p: p["cluster"])


def summarize_fixture_scores(pairs, precision, recall, f1):
    """Validate BERTScore-shaped outputs and mean aggregation, without scoring text.

    This helper is tested with synthetic arrays only. Negative values are allowed
    (baseline rescaling may produce them); require finiteness and exact lengths.
    """
    if not pairs:
        raise ValueError("No aligned pairs")
    arrays = {}
    for name, values in (("precision", precision), ("recall", recall), ("f1", f1)):
        values = list(values)
        if len(values) != len(pairs):
            raise ValueError("Metric/pair count mismatch")
        if any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v)
               for v in values):
            raise ValueError("Invalid metric value")
        arrays[name] = values
    return {
        "evaluation_status": "fixture_aggregation_only",
        "count": len(pairs),
        "metric": "BERTScore",
        "historical_model": METRIC_MODEL,
        "reference_kind": REFERENCE_KIND,
        "means": {name: math.fsum(values)/len(values) for name, values in arrays.items()},
        "per_cluster": [{"cluster": pair["cluster"], "reference_chunk_id": pair["reference_chunk_id"],
                         **{name: values[i] for name, values in arrays.items()}}
                        for i, pair in enumerate(pairs)],
        "limitation": LIMITATION,
    }


def save_report(report, output):
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with Path(output).open("x", encoding="utf-8") as file:
        file.write(payload)
