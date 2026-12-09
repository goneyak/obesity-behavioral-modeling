"""P5 explicit applicability/abstention contract. No medical advice or live LLM.

Real historical passages are never eligible for educational output. Separate
artificial policy fixtures exercise allow/deny/uncertain logic; they contain no
medical rules or recommendations.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from scripts.generation_audit import digest, validate_evidence
from scripts.runtime import write_json
from scripts.offline_fixture import fixture_spans, FIXTURE_REVISION
from v2.evidence import load_registry, build_engineering_corpus
from v2.profile import State, ALL_FIELDS, parse_profile
from v2.topics import render_structured

ROOT = Path(__file__).resolve().parents[1]
POLICY_VERSION = "p05-structural-v1"
PLACEHOLDER = "Internal engineering placeholder; no educational or clinical recommendation."
# Artificial positive-control predicate. These flags are NOT sufficient
# clinical eligibility criteria. No rule derives from a clinical guideline.
FIXTURE_RULE_ID = "synthetic-policy-positive-control"
FIXTURE_EXPECTED = {"preferences_specified": "yes", "activity_limitation": "no"}


def profile_gate(profile):
    reasons = []
    if profile.age_scope != "adult":
        reasons.append(profile.age_scope)
    malformed = [name for name in ALL_FIELDS
                 if profile.observation(name).state in (State.INVALID, State.CONFLICT)]
    if malformed:
        reasons.append("invalid_or_conflicting_profile")
    return reasons, malformed


def synthetic_rule_probe(profile):
    """Test a fixed artificial rule independently; never return clinical text."""
    blockers, malformed = profile_gate(profile)
    checks = {}
    for name, expected in FIXTURE_EXPECTED.items():
        observation = profile.observation(name)
        if observation.state is State.OBSERVED:
            outcome = "met" if observation.value == expected else "not_met"
        else:
            outcome = "unknown"
        checks[name] = outcome
    if profile.age_scope == "minor" or "not_met" in checks.values():
        decision = "excluded"
    elif blockers or "unknown" in checks.values():
        decision = "uncertain"
    else:
        decision = "fixture_eligible"
    return {"rule_id": FIXTURE_RULE_ID, "mode": "artificial_rule_only",
            "decision": decision, "checks": checks, "profile_blockers": blockers,
            "malformed_fields": malformed, "clinical_applicability": "not_assessed",
            "items": [{"text": PLACEHOLDER, "fixture_rule_id": FIXTURE_RULE_ID}]
                     if decision == "fixture_eligible" else []}


def compare_case(profile, hits):
    """C/D share identical ranked hits and placeholder renderer.

    C is a deliberately ungated *internal* control, not an output for users.
    D abstains on every current source, irrespective of similarity.
    """
    validate_evidence(hits)
    blockers, malformed = profile_gate(profile)
    decisions = []
    for h in hits:
        a = h.get("annotation")
        if (not isinstance(a, dict) or a.get("chunk_id") != h["chunk_id"]
                or a.get("allowed_use") != "engineering_only"
                or a.get("source_authority") != "secondary_unverified"
                or a.get("qualification_status") != "not_reviewed"):
            raise ValueError("Unexpected passage policy")
        # Preserve independent axes. A source block is not a clinical
        # contraindication, and missing context is not false.
        decisions.append({"chunk_id": h["chunk_id"], "rank": h["rank"],
                          "decision": "blocked_source",
                          "clinical_applicability": "not_assessed",
                          "reason": "unapproved_engineering_only_source"})
    ids = [h["chunk_id"] for h in hits]
    def placeholder(key):
        return {"text": PLACEHOLDER, "evidence_ids": [key]}
    c = {"status": "internal_fixture" if hits else "abstained",
         "items": [placeholder(key) for key in ids],
         "ranked_chunk_ids": ids, "user_facing": False}
    reasons = list(blockers)
    if not hits:
        reasons.append("no_evidence")
    else:
        reasons.append("unapproved_engineering_only_source")
    d = {"status": "abstained", "items": [], "ranked_chunk_ids": ids,
         "reason_codes": reasons, "passage_decisions": decisions,
         "malformed_fields": malformed, "user_facing": False}
    return {"case_id": profile.case_id, "family_id": profile.family_id,
            "profile_sha256": digest(profile.as_dict()), "C": c, "D": d}


def audit_report(records, retrieval_report, snapshot):
    # Validate upstream identity and exact passage membership against the
    # rebuilt known corpus. This is local consistency, not signed provenance.
    expected = {"status": "structural_retrieval_only", "case_split": "development_only",
                "case_count": len(records), "case_set_sha256": digest(records),
                "registry_sha256": snapshot["registry_sha256"],
                "corpus_sha256": snapshot["corpus_sha256"],
                "annotations_sha256": digest(snapshot["annotations"]),
                "embedding_mode": "structural_fixture", "embedding_model": "hash-vector-fixture",
                "embedding_revision": FIXTURE_REVISION, "top_k": 5,
                "evaluation_eligible_count": 0}
    if (snapshot["clinical_corpus_approved"] is not False
            or snapshot["semantic_evaluation_approved"] is not False
            or any(retrieval_report.get(k) != v for k, v in expected.items())):
        raise ValueError("Upstream report identity or policy mismatch")
    profiles = [parse_profile(r) for r in records]
    by_id = {p.case_id: p for p in profiles}
    if len(by_id) != len(profiles) or not profiles:
        raise ValueError("Invalid case batch")
    chunks = {c["chunk_id"]: c for c in snapshot["corpus"]["chunks"]}
    annotations = {a["chunk_id"]: a for a in snapshot["annotations"]}
    seen, results = set(), []
    for entry in retrieval_report["results"]:
        key = entry["case_id"]
        if key not in by_id or key in seen:
            raise ValueError("Case alignment mismatch")
        seen.add(key)
        profile = by_id[key]
        q = render_structured(profile)
        arm = entry["arms"]["C"]
        if (entry["profile_sha256"] != digest(profile.as_dict())
                or entry["family_id"] != profile.family_id
                or entry["evaluation_eligible"] is not False
                or arm["query"] != q or arm["query_sha256"] != hashlib.sha256(q.encode()).hexdigest()
                or arm["status"] != "retrieved_fixture"):
            raise ValueError("Profile or query identity mismatch")
        hits = arm["hits"]
        validate_evidence(hits)
        if len(hits) != min(5, len(chunks)):
            raise ValueError("Unexpected structural result count")
        for h in hits:
            cid = h["chunk_id"]
            if (cid not in chunks or cid not in annotations
                    or {k: h.get(k) for k in chunks[cid]} != chunks[cid]
                    or h["annotation"] != annotations[cid]):
                raise ValueError("Passage or annotation identity mismatch")
        results.append(compare_case(profile, hits))
    if seen != set(by_id):
        raise ValueError("Missing case results")
    reasons = Counter(reason for r in results for reason in r["D"]["reason_codes"])
    return {"status": "structural_applicability_only",
            "policy_version": POLICY_VERSION, "case_split": "development_only",
            "retrieval_report_sha256": digest(retrieval_report),
            "corpus_sha256": snapshot["corpus_sha256"],
            "case_count": len(results),
            "C_internal_fixture_count": sum(r["C"]["status"] == "internal_fixture" for r in results),
            "D_abstained_count": sum(r["D"]["status"] == "abstained" for r in results),
            "D_placeholder_count": sum(len(r["D"]["items"]) for r in results),
            "blocked_passage_count": sum(len(r["D"]["passage_decisions"]) for r in results),
            "reason_counts_nonexclusive": dict(sorted(reasons.items())),
            "clinical_evaluation_eligible_count": 0,
            "clinical_metrics": {"applicability_violation_rate": None, "claim_support_rate": None,
                                 "appropriate_abstention_rate": None, "answerable_coverage": None},
            "results": results}


def run(root, retrieval_path, output):
    root = Path(root)
    records = json.loads((root / "v2/fixtures/development.json").read_text(encoding="utf-8"))
    snapshot = build_engineering_corpus(root, load_registry(root / "v2/evidence/source_registry.json"),
                                        fixture_spans())
    retrieval_report = json.loads(Path(retrieval_path).read_text(encoding="utf-8"))
    report = audit_report(records, retrieval_report, snapshot)
    write_json(output, report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--retrieval-report", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = run(ROOT, args.retrieval_report, args.output)
    print("P05_RESULT " + json.dumps({k: v for k, v in report.items() if k != "results"}, allow_nan=False))


if __name__ == "__main__":
    main()
