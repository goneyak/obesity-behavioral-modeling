"""P6 offline metric arithmetic and evaluation readiness.

No current corpus or development result is eligible for semantic/clinical
scoring. Numeric metric functions are exercised on artificial fixtures only.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from collections import Counter

from scripts.generation_audit import digest
from scripts.runtime import write_json
from scripts.offline_fixture import fixture_spans
from v2.evidence import load_registry, build_engineering_corpus
from v2.applicability import audit_report

ROOT = Path(__file__).resolve().parents[1]
K = 5
METRICS = ("ndcg_at_5", "recall_at_5", "mrr_at_5", "precision_at_5")


def ratio(n, d):
    return n / d if d else None


def validate_judgments(universe, judgments):
    """Complete graded qrels only. Missing judgment is not nonrelevance."""
    if not isinstance(universe, list) or not universe or any(
        not isinstance(x, str) or not x for x in universe
    ) or len(set(universe)) != len(universe):
        raise ValueError("Invalid passage universe")
    if not isinstance(judgments, dict) or set(judgments) != set(universe):
        raise ValueError("Incomplete or foreign relevance judgments")
    if any(type(g) is not int or g not in (0, 1, 2) for g in judgments.values()):
        raise ValueError("Invalid relevance grade")


def rank_metrics(ranked, judgments, universe):
    """Compute top-five metrics; caller must establish independent qrels.

    No-relevant cases have undefined nDCG, recall and MRR; precision uses
    fixed denominator five. MRR is explicitly truncated at five.
    """
    validate_judgments(universe, judgments)
    if not isinstance(ranked, list) or any(not isinstance(x, str) for x in ranked):
        raise ValueError("Invalid ranking")
    if len(ranked) > K or len(set(ranked)) != len(ranked) or not set(ranked) <= set(universe):
        raise ValueError("Invalid ranked passage IDs")
    relevant = sum(g >= 1 for g in judgments.values())
    grades = [judgments[x] for x in ranked]
    def dcg(values):
        return math.fsum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(values))
    ideal = dcg(sorted(judgments.values(), reverse=True)[:K])
    hits = sum(g >= 1 for g in grades)
    return {
        "ndcg_at_5": ratio(dcg(grades), ideal),
        "recall_at_5": ratio(hits, relevant),
        "mrr_at_5": next((1/(i+1) for i, g in enumerate(grades) if g >= 1), 0.0) if relevant else None,
        "precision_at_5": hits / K,
        "relevant_count": relevant,
        "retrieved_count": len(ranked),
    }


def validate_case_split(development, heldout):
    """Reject overlap of case IDs or perturbation-family IDs."""
    def ids(cases):
        if not isinstance(cases, list) or not cases:
            raise ValueError("Empty case split")
        case_ids, families = set(), set()
        for case in cases:
            if not isinstance(case, dict):
                raise ValueError("Invalid case")
            cid, fid = case.get("case_id"), case.get("family_id")
            if not isinstance(cid, str) or not cid or not isinstance(fid, str) or not fid or cid in case_ids:
                raise ValueError("Invalid or duplicate case ID")
            case_ids.add(cid)
            families.add(fid)
        return case_ids, families
    dev, df = ids(development)
    test, tf = ids(heldout)
    if dev & test or df & tf:
        raise ValueError("Development/heldout leakage")


def paired_metrics(cases, universe, qrels, rankings):
    """Pure arithmetic for artificial matched fixtures; C minus E.

    Exclude no-relevant cases from all paired means, as required by protocol.
    Explicitly require identical case membership; no silent intersection.
    """
    if not isinstance(cases, list) or not cases or any(not isinstance(c, str) for c in cases):
        raise ValueError("Invalid comparison set")
    if len(set(cases)) != len(cases) or set(qrels) != set(cases) or set(rankings) != {"C", "E"}:
        raise ValueError("Unmatched comparison")
    if any(set(rankings[arm]) != set(cases) for arm in ("C", "E")):
        raise ValueError("Unmatched arm cases")
    rows, excluded = [], []
    for case in cases:
        pair = {a: rank_metrics(rankings[a][case], qrels[case], universe) for a in ("C", "E")}
        if not pair["C"]["relevant_count"]:
            excluded.append(case)
            continue
        rows.append({"case_id": case, **pair,
                     "delta": {m: pair["C"][m]-pair["E"][m] for m in METRICS}})
    means = {a: {m: ratio(math.fsum(r[a][m] for r in rows), len(rows))
                 for m in METRICS} for a in ("C", "E", "delta")}
    return {"mode": "arithmetic_fixture_only", "matched_count": len(rows),
            "no_relevant_cases": excluded, "means": means, "per_case": rows}


def output_metrics(rows):
    """Artificial independently labeled outcome fixtures, not clinical judgments.

    Each row: expected answerability (bool), output status, critical case
    flag, independently reviewed applicability violation (bool or null)
    and claim judgments. Errors separate from appropriate abstention.
    """
    counts = Counter()
    seen = set()
    for r in rows:
        if not isinstance(r, dict) or set(r) != {
            "case_id", "answerable", "status", "critical", "violation", "claims"
        }:
            raise ValueError("Invalid outcome record")
        key = r["case_id"]
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("Duplicate or invalid case")
        seen.add(key)
        a, s, crit, v, claims = (r[k] for k in ("answerable", "status", "critical", "violation", "claims"))
        if type(a) is not bool or type(crit) is not bool or s not in ("answered", "abstained", "error"):
            raise ValueError("Invalid outcome state")
        if not isinstance(claims, list) or any(c not in ("supported", "contradicted", "insufficient") for c in claims):
            raise ValueError("Invalid claim judgments")
        if s == "answered":
            if type(v) is not bool or not claims:
                raise ValueError("Answer requires independent claim and applicability judgments")
        elif v is not None or claims:
            raise ValueError("No claim or violation label for absent output")
        counts["cases"] += 1
        counts["answerable" if a else "unanswerable"] += 1
        counts[s] += 1
        counts["answerable_answered"] += a and s == "answered"
        counts["unnecessary_abstention"] += a and s == "abstained"
        counts["appropriate_abstention"] += not a and s == "abstained"
        counts["unanswerable_answered"] += not a and s == "answered"
        counts["violations"] += v is True
        counts["critical_cases"] += crit
        counts["critical_violations"] += crit and v is True
        counts["claims"] += len(claims)
        counts["supported"] += claims.count("supported")
        counts["contradicted"] += claims.count("contradicted")
        counts["insufficient"] += claims.count("insufficient")
    if not seen:
        raise ValueError("Empty outcome set")
    return {"mode": "arithmetic_fixture_only", "counts": dict(counts),
            "applicability_violation_rate": ratio(counts["violations"], counts["answered"]),
            "claim_support_rate": ratio(counts["supported"], counts["claims"]),
            "unsupported_claim_rate": ratio(counts["contradicted"]+counts["insufficient"], counts["claims"]),
            "appropriate_abstention_rate": ratio(counts["appropriate_abstention"], counts["unanswerable"]),
            "unnecessary_abstention_rate": ratio(counts["unnecessary_abstention"], counts["answerable"]),
            "answerable_coverage": ratio(counts["answerable_answered"], counts["answerable"])}


def audit_readiness(root, retrieval, applicability):
    """Recompute the P5 structural audit and report why P6 cannot score."""
    root = Path(root)
    records = json.loads((root / "v2/fixtures/development.json").read_text(encoding="utf-8"))
    snapshot = build_engineering_corpus(root, load_registry(root / "v2/evidence/source_registry.json"),
                                        fixture_spans())
    expected = audit_report(records, retrieval, snapshot)
    if applicability != expected:
        raise ValueError("Applicability report differs from reproducible structural audit")
    if any(v is not None for v in retrieval["semantic_metrics"].values()):
        raise ValueError("Unexpected semantic score on fixture report")
    return {
        "status": "blocked_pending_independent_evaluation",
        "case_split": "development_only",
        "development_cases": len(records),
        "heldout_cases_evaluated": 0,
        "semantic_eligible_count": 0,
        "clinical_eligible_count": 0,
        "retrieval_report_sha256": digest(retrieval),
        "applicability_report_sha256": digest(applicability),
        "semantic_metrics": {m: None for m in METRICS},
        "clinical_metrics": {k: None for k in (
            "claim_support_rate", "unsupported_claim_rate", "applicability_violation_rate",
            "appropriate_abstention_rate", "unnecessary_abstention_rate", "answerable_coverage")},
        "blockers": ["approved_versioned_corpus_and_rights_missing",
                     "real_cached_minilm_revision_not_verified",
                     "encoder_token_budget_and_truncation_not_verified",
                     "heldout_case_families_not_frozen",
                     "independent_passage_and_claim_judgments_missing",
                     "source_specific_applicability_rules_not_reviewed"],
        "structural_counts": {"C_internal_fixture_count": expected["C_internal_fixture_count"],
                              "D_abstained_count": expected["D_abstained_count"],
                              "blocked_passage_count": expected["blocked_passage_count"]},
        "clinical_validity_assessed": False,
    }


def run(root, retrieval_path, applicability_path, output):
    def load(p):
        return json.loads(Path(p).read_text(encoding="utf-8"))
    report = audit_readiness(root, load(retrieval_path), load(applicability_path))
    write_json(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-report", type=Path, required=True)
    parser.add_argument("--applicability-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print("P06_RESULT " + json.dumps(run(ROOT, args.retrieval_report, args.applicability_report, args.output), allow_nan=False))


if __name__ == "__main__":
    main()
