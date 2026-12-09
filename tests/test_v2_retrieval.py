import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.clustering_audit import run as fit_legacy
from scripts.offline_fixture import FixtureEmbedder, FIXTURE_REVISION, fixture_spans
from scripts.rag_retrieval import build_index
from v2.evidence import load_registry, build_engineering_corpus
from v2.profile import parse_profile
from v2.retrieval import ROOT, ARMS, load_legacy, legacy_query, retrieve_cases, run


class MatchedRetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.path = Path(tmp.name)
        cls.source = ROOT / "data/obesity.csv"
        cls.legacy_dir = cls.path / "legacy"
        fit_legacy(cls.source, cls.legacy_dir)
        cls.legacy = load_legacy(cls.legacy_dir, cls.source)
        cls.records = json.loads((ROOT / "v2/fixtures/development.json").read_text())
        cls.snapshot = build_engineering_corpus(ROOT, load_registry(), fixture_spans())
        cls.manifest, cls.vectors = build_index(cls.snapshot["corpus"], FixtureEmbedder(),
                                                FIXTURE_REVISION, cls.path / "index",
                                                mode="structural_fixture")

    def test_actual_medoid_transform_and_exclusion(self):
        query, key, reason = legacy_query(parse_profile(self.records[0]), self.legacy)
        self.assertIsNone(reason)
        self.assertEqual(query, self.legacy["summaries"][key]["summary"])
        self.assertEqual(legacy_query(parse_profile(self.records[3]), self.legacy)[2], "not_adult")
        self.assertEqual(legacy_query(parse_profile(self.records[7]), self.legacy)[2], "incomplete_legacy_inputs")
        outside = {**self.records[0], "fields": {**self.records[0]["fields"], "Age": 70}}
        self.assertEqual(legacy_query(parse_profile(outside), self.legacy)[2], "outside_legacy_observed_age_range")
        tie = {**self.legacy, "centers": np.zeros_like(self.legacy["centers"])}
        self.assertEqual(legacy_query(parse_profile(self.records[0]), tie)[1], 0)

    def test_matched_arms_and_provenance(self):
        results = retrieve_cases(self.records, self.legacy, self.snapshot, self.manifest, self.vectors)
        self.assertEqual(len(results), 10)
        self.assertEqual(sum(r["arms"]["B"]["status"] == "retrieved_fixture" for r in results), 5)
        for r in results:
            self.assertEqual(tuple(r["arms"]), ARMS)
            self.assertFalse(r["evaluation_eligible"])
            for arm in r["arms"].values():
                if arm["status"] == "excluded":
                    self.assertEqual(arm["hits"], [])
                    continue
                self.assertEqual(len(arm["hits"]), 5)
                self.assertEqual([h["rank"] for h in arm["hits"]], list(range(1, 6)))
                self.assertTrue(all(h["chunk_id"] == h["annotation"]["chunk_id"]
                                    and h["annotation"]["allowed_use"] == "engineering_only"
                                    for h in arm["hits"]))
        self.assertEqual(results, retrieve_cases(self.records, self.legacy, self.snapshot,
                                                 self.manifest, self.vectors))

    def test_identity_invariance_and_fixture_gate(self):
        a = self.records[0]
        b = {**a, "case_id": "renamed", "family_id": "renamed"}
        x, y = retrieve_cases([a, b], self.legacy, self.snapshot, self.manifest, self.vectors)
        self.assertEqual(x["arms"], y["arms"])
        with self.assertRaises(ValueError):
            retrieve_cases([a, a], self.legacy, self.snapshot, self.manifest, self.vectors)
        with self.assertRaises(ValueError):
            retrieve_cases([a], self.legacy, self.snapshot,
                           {**self.manifest, "embedding_mode": "local_semantic"}, self.vectors)
        with self.assertRaises(ValueError):
            retrieve_cases([a], self.legacy, {**self.snapshot, "clinical_corpus_approved": True},
                           self.manifest, self.vectors)

    def test_exclusive_report_and_null_metrics(self):
        out = self.path / "report"
        report = run(ROOT, out, self.legacy_dir)
        self.assertEqual(report["evaluation_eligible_count"], 0)
        self.assertTrue(all(v is None for v in report["semantic_metrics"].values()))
        self.assertEqual(report["arm_counts"]["B"], {"retrieved_fixture": 5, "excluded": 5})
        raw = (out / "matched_retrieval.json").read_bytes()
        with self.assertRaises(FileExistsError):
            run(ROOT, out, self.legacy_dir)
        self.assertEqual(raw, (out / "matched_retrieval.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
