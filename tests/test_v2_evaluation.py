import copy
import math
import tempfile
import unittest
from pathlib import Path

from scripts.clustering_audit import run as fit_legacy
from v2.retrieval import run as retrieve
from v2.applicability import run as apply
from v2.evaluation import ROOT, rank_metrics, paired_metrics, validate_case_split, output_metrics, audit_readiness, run


class EvaluationArithmeticTests(unittest.TestCase):
    def setUp(self):
        self.ids = ["a", "b", "c", "d", "e", "f"]
        self.qrels = {"a": 2, "b": 1, "c": 0, "d": 0, "e": 0, "f": 1}

    def test_hand_calculated_rank_metrics(self):
        r = rank_metrics(["c", "a", "d", "b", "e"], self.qrels, self.ids)
        ideal = 3 + 1/math.log2(3) + 1/math.log2(4)
        self.assertAlmostEqual(r["ndcg_at_5"], (3/math.log2(3)+1/math.log2(5))/ideal)
        self.assertAlmostEqual(r["recall_at_5"], 2/3)
        self.assertEqual(r["mrr_at_5"], .5)
        self.assertEqual(r["precision_at_5"], .4)
        empty = rank_metrics([], self.qrels, self.ids)
        self.assertEqual(empty["ndcg_at_5"], 0)
        none = rank_metrics(["a"], dict.fromkeys(self.ids, 0), self.ids)
        self.assertIsNone(none["ndcg_at_5"])
        self.assertIsNone(none["recall_at_5"])
        self.assertIsNone(none["mrr_at_5"])

    def test_reject_unjudged_duplicates_and_invalid_grades(self):
        for ranking in (["a", "a"], ["unknown"], self.ids):
            with self.assertRaises(ValueError):
                rank_metrics(ranking, self.qrels, self.ids)
        for q in ({k:v for k,v in self.qrels.items() if k != "f"}, {**self.qrels, "a": True},
                  {**self.qrels, "a": 3}):
            with self.assertRaises(ValueError):
                rank_metrics(["a"], q, self.ids)

    def test_paired_means_and_no_relevant_exclusion(self):
        q = {"x": self.qrels, "y": dict.fromkeys(self.ids, 0)}
        ranks = {"C": {"x": ["a","b","f"], "y": []}, "E": {"x": ["c"], "y": ["a"]}}
        r = paired_metrics(["x","y"], self.ids, q, ranks)
        self.assertEqual(r["matched_count"], 1)
        self.assertEqual(r["no_relevant_cases"], ["y"])
        self.assertAlmostEqual(r["means"]["delta"]["ndcg_at_5"], 1)
        with self.assertRaises(ValueError):
            paired_metrics(["x","y"], self.ids, q, {**ranks, "E": {"x": ["c"]}})

    def test_family_leakage(self):
        dev = [{"case_id": "d", "family_id": "f"}]
        validate_case_split(dev, [{"case_id": "t", "family_id": "g"}])
        for case in ({"case_id": "t", "family_id": "f"}, {"case_id": "d", "family_id": "g"}):
            with self.assertRaises(ValueError):
                validate_case_split(dev, [case])

    def test_claim_and_abstention_denominators(self):
        def row(key, a, s, v=None, claims=None, critical=False):
            return {"case_id": key, "answerable": a, "status": s, "critical": critical,
                    "violation": v, "claims": claims or []}
        rows = [row("a", True, "answered", False, ["supported","insufficient"]),
                row("b", True, "abstained"), row("c", False, "abstained", critical=True),
                row("d", False, "answered", True, ["contradicted"], critical=True),
                row("e", False, "error")]
        r = output_metrics(rows)
        self.assertEqual(r["claim_support_rate"], 1/3)
        self.assertEqual(r["unsupported_claim_rate"], 2/3)
        self.assertEqual(r["applicability_violation_rate"], .5)
        self.assertEqual(r["appropriate_abstention_rate"], 1/3)
        self.assertEqual(r["answerable_coverage"], .5)
        self.assertEqual(r["counts"]["critical_violations"], 1)
        self.assertEqual(r["counts"]["error"], 1)
        self.assertIsNone(output_metrics([rows[1]])["claim_support_rate"])
        with self.assertRaises(ValueError):
            output_metrics([row("a", True, "answered")])

class ReadinessTests(unittest.TestCase):
    def test_real_structural_reports_remain_unscored(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            fit_legacy(ROOT / "data/obesity.csv", p / "legacy")
            retrieval = retrieve(ROOT, p / "retrieval", p / "legacy")
            rp = p / "retrieval/matched_retrieval.json"
            ap = p / "applicability.json"
            applicability = apply(ROOT, rp, ap)
            result = run(ROOT, rp, ap, p / "evaluation.json")
            self.assertEqual(result["heldout_cases_evaluated"], 0)
            self.assertTrue(all(v is None for v in result["semantic_metrics"].values()))
            self.assertTrue(all(v is None for v in result["clinical_metrics"].values()))
            self.assertEqual(result["structural_counts"]["D_abstained_count"], 10)
            bad = copy.deepcopy(applicability)
            bad["D_abstained_count"] = 0
            with self.assertRaises(ValueError):
                audit_readiness(ROOT, retrieval, bad)
            bad = copy.deepcopy(retrieval)
            bad["semantic_metrics"]["ndcg_at_5"] = 1
            # Even if the matching upstream structural report is recomputed,
            # a semantic score on a structural result cannot pass readiness.
            from v2.applicability import audit_report
            from v2.evidence import load_registry, build_engineering_corpus
            from scripts.offline_fixture import fixture_spans
            import json
            records = json.loads((ROOT / "v2/fixtures/development.json").read_text())
            updated = audit_report(records, bad, build_engineering_corpus(ROOT, load_registry(), fixture_spans()))
            with self.assertRaises(ValueError):
                audit_readiness(ROOT, bad, updated)
            with self.assertRaises(FileExistsError):
                run(ROOT, rp, ap, p / "evaluation.json")


if __name__ == "__main__":
    unittest.main()
