import tempfile
import unittest
from pathlib import Path

import numpy as np
from nltk.tokenize import PunktSentenceTokenizer

from scripts.rag_retrieval import build_corpus, build_index, retrieve
from scripts.generation_audit import run_batch, HISTORICAL_MODEL
from scripts.llm_evaluation import (
    audit_mock_batch, prepare_historical_pairs, summarize_fixture_scores, save_report,
)

ROOT = Path(__file__).resolve().parents[1]


class MockEmbedding:
    def encode(self, texts, **kwargs):
        return np.tile([1., 0.], (len(texts), 1))


class LLMEvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        corpus = build_corpus(ROOT / "data/guidelines", PunktSentenceTokenizer().span_tokenize)
        self.embedder = MockEmbedding()
        self.manifest, self.vectors = build_index(corpus, self.embedder, "a"*40, self.path / "index")
        p = {"cluster": 0, "n": 10, "minors": 0, "summary": "Synthetic aggregate",
             "source_sha256": "b"*64}
        self.profiles = [p, {**p, "cluster": 1, "minors": 1}]
        self.results = run_batch(self.profiles, self.search)

    def search(self, q, k):
        return retrieve(q, k, self.manifest, self.vectors, self.embedder)

    def test_mock_not_scored_and_alignment_by_id(self):
        report = audit_mock_batch(self.profiles, self.results[::-1])
        self.assertEqual(report["eligible_count"], 0)
        self.assertIsNone(report["f1"])
        self.assertEqual(report["excluded_status_counts"], {"abstained": 1, "mock": 1})
        self.assertEqual(report["reason_counts"], {"contains_minors": 1, "fixture_only": 1})
        with self.assertRaises(ValueError):
            prepare_historical_pairs(self.results)

    def test_misalignment_and_wrong_states_rejected(self):
        for bad in (self.results[:1], [self.results[0], self.results[0]],
                    [{**self.results[0], "profile_sha256": "0"*64}, self.results[1]],
                    [self.results[0], {**self.results[1], "reason": "no_evidence"}]):
            with self.assertRaises(ValueError):
                audit_mock_batch(self.profiles, bad)

    def test_no_evidence_and_failure_are_not_scores(self):
        p = self.profiles[:1]
        no_hits = run_batch(p, lambda q, k: [])
        def fail(q, k):
            raise RuntimeError("fixture")
        error = run_batch(p, fail)
        for r, reason in ((no_hits, "no_evidence"), (error, "retrieval_failed")):
            report = audit_mock_batch(p, r)
            self.assertEqual(report["eligible_count"], 0)
            self.assertEqual(report["reason_counts"], {reason: 1})
            self.assertIsNone(report["precision"])

    def test_historical_pairing_contract_on_synthetic_fixture(self):
        # Schema fixture, not a genuine generated recommendation or evidence of quality.
        hits = self.search("fixture", 3)
        fixture = {"cluster": 7, "execution_mode": "archived_real",
                   "generation_model": HISTORICAL_MODEL, "recommendation": "Fixture only",
                   "retrieved": hits}
        pairs = prepare_historical_pairs([fixture, {**fixture, "cluster": 2}])
        self.assertEqual([p["cluster"] for p in pairs], [2, 7])
        self.assertEqual(pairs[0]["reference_chunk_id"], hits[0]["chunk_id"])
        self.assertEqual(pairs[0]["reference"], hits[0]["chunk"])
        with self.assertRaises(ValueError):
            prepare_historical_pairs([fixture, fixture])
        with self.assertRaises(ValueError):
            prepare_historical_pairs([{**fixture, "retrieved": []}])
        report = summarize_fixture_scores(pairs, [0.8, 0.6], [0.5, 0.7], [0.61, 0.65])
        self.assertAlmostEqual(report["means"]["precision"], 0.7)
        self.assertAlmostEqual(report["means"]["recall"], 0.6)
        self.assertAlmostEqual(report["means"]["f1"], 0.63)
        self.assertEqual(report["evaluation_status"], "fixture_aggregation_only")
        self.assertEqual(report["per_cluster"][0]["cluster"], 2)
        with self.assertRaises(ValueError):
            summarize_fixture_scores(pairs, [0.8], [0.5, 0.7], [0.61, 0.65])
        with self.assertRaises(ValueError):
            summarize_fixture_scores(pairs, [float("nan"), 0.6], [0.5, 0.7], [0.61, 0.65])

    def test_report_never_overwrites(self):
        report = audit_mock_batch(self.profiles, self.results)
        path = self.path / "evaluation.json"
        save_report(report, path)
        first = path.read_bytes()
        with self.assertRaises(FileExistsError):
            save_report(report, path)
        self.assertEqual(path.read_bytes(), first)


if __name__ == "__main__":
    unittest.main()
