import copy
import json
import tempfile
import unittest
from pathlib import Path

from scripts.clustering_audit import run as fit_legacy
from scripts.offline_fixture import fixture_spans
from v2.profile import parse_profile
from v2.evidence import load_registry, build_engineering_corpus
from v2.retrieval import run as run_retrieval
from v2.applicability import ROOT, synthetic_rule_probe, compare_case, audit_report, run


class ApplicabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.path = Path(tmp.name)
        cls.records = json.loads((ROOT / "v2/fixtures/development.json").read_text())
        cls.snapshot = build_engineering_corpus(ROOT, load_registry(), fixture_spans())
        fit_legacy(ROOT / "data/obesity.csv", cls.path / "legacy")
        cls.retrieval = run_retrieval(ROOT, cls.path / "retrieval", cls.path / "legacy")

    def test_actual_development_report_all_sources_blocked(self):
        report = audit_report(self.records, self.retrieval, self.snapshot)
        self.assertEqual(report["case_count"], 10)
        self.assertEqual(report["C_internal_fixture_count"], 10)
        self.assertEqual(report["D_abstained_count"], 10)
        self.assertEqual(report["blocked_passage_count"], 50)
        self.assertEqual(report["D_placeholder_count"], 0)
        self.assertTrue(all(v is None for v in report["clinical_metrics"].values()))
        for r in report["results"]:
            self.assertEqual(r["C"]["ranked_chunk_ids"], r["D"]["ranked_chunk_ids"])
            self.assertFalse(r["C"]["user_facing"])
            self.assertEqual(r["D"]["items"], [])

    def test_artificial_rule_positive_negative_and_unknown(self):
        original = self.records[0]
        def probe(**patch):
            return synthetic_rule_probe(parse_profile({**original, "fields": {
                **original["fields"], "preferences_specified": "yes", "activity_limitation": "no",
                **patch}}))
        self.assertEqual(probe()["decision"], "fixture_eligible")
        self.assertEqual(len(probe()["items"]), 1)
        self.assertEqual(probe(Age=17)["decision"], "excluded")
        self.assertEqual(probe(Age=None)["decision"], "uncertain")
        self.assertEqual(probe(activity_limitation="yes")["decision"], "excluded")
        for value in (None, ["yes", "no"], True):
            self.assertEqual(probe(activity_limitation=value)["decision"], "uncertain")
            self.assertFalse(probe(activity_limitation=value)["items"])
        self.assertEqual(probe(FAF=[1, 3])["decision"], "uncertain")
        self.assertEqual(probe()["clinical_applicability"], "not_assessed")

    def test_no_evidence_and_perturbation(self):
        p = parse_profile(self.records[0])
        empty = compare_case(p, [])
        self.assertEqual(empty["D"]["reason_codes"], ["no_evidence"])
        self.assertFalse(empty["C"]["items"])
        report = audit_report(self.records, self.retrieval, self.snapshot)
        by = {r["case_id"]: r for r in report["results"]}
        self.assertIn("minor", by["dev-04"]["D"]["reason_codes"])
        self.assertIn("age_unknown", by["dev-05"]["D"]["reason_codes"])
        self.assertIn("invalid_or_conflicting_profile", by["dev-08"]["D"]["reason_codes"])
        self.assertEqual(by["dev-09"]["D"]["malformed_fields"], ["FCVC", "TUE"])

    def test_tamper_and_identity_rejected(self):
        for edit in ("profile", "annotation", "query", "missing", "mode"):
            bad = copy.deepcopy(self.retrieval)
            if edit == "profile":
                bad["results"][0]["profile_sha256"] = "bad"
            elif edit == "annotation":
                bad["results"][0]["arms"]["C"]["hits"][0]["annotation"]["allowed_use"] = "approved"
            elif edit == "query":
                bad["results"][0]["arms"]["C"]["query"] = "modified"
            elif edit == "missing":
                bad["results"].pop()
            else:
                bad["embedding_mode"] = "local_semantic"
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                audit_report(self.records, bad, self.snapshot)

    def test_exclusive_output(self):
        out = self.path / "applicability.json"
        source = self.path / "retrieval/matched_retrieval.json"
        run(ROOT, source, out)
        raw = out.read_bytes()
        with self.assertRaises(FileExistsError):
            run(ROOT, source, out)
        self.assertEqual(raw, out.read_bytes())


if __name__ == "__main__":
    unittest.main()
