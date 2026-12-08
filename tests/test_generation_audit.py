import tempfile
import unittest
from pathlib import Path

import numpy as np
from nltk.tokenize import PunktSentenceTokenizer

from scripts.rag_retrieval import build_corpus, build_index, retrieve
from scripts.generation_audit import run_batch, run_cluster, save_results, build_prompt

ROOT = Path(__file__).resolve().parents[1]


class MockEmbedding:
    def encode(self, texts, **kwargs):
        return np.tile([1., 0.], (len(texts), 1))


class GenerationAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        corpus = build_corpus(ROOT / "data/guidelines", PunktSentenceTokenizer().span_tokenize)
        self.embedder = MockEmbedding()
        self.manifest, self.vectors = build_index(corpus, self.embedder, "a"*40,
                                                  Path(self.tmp.name) / "index")
        self.profile = {"cluster": 0, "n": 10, "minors": 0, "summary": "Synthetic aggregate",
                        "source_sha256": "b"*64}
        self.calls = 0

    def search(self, q, k):
        self.calls += 1
        return retrieve(q, k, self.manifest, self.vectors, self.embedder)

    def test_actual_corpus_mock_batch_one_retrieval_per_cluster(self):
        results = run_batch([self.profile, {**self.profile, "cluster": 1}], self.search)
        self.assertEqual(self.calls, 2)
        for r in results:
            self.assertEqual(r["status"], "mock")
            self.assertEqual(r["execution_mode"], "mock_only")
            self.assertEqual(len(r["retrieved"]), 5)
            self.assertTrue(all(i["evidence_ids"][0] in {h["chunk_id"] for h in r["retrieved"]}
                                for i in r["items"]))
            self.assertEqual(len(r["prompt_sha256"]), 64)

    def test_minor_and_no_evidence_abstention(self):
        r = run_cluster({**self.profile, "minors": 1}, self.search)
        self.assertEqual(r["reason"], "contains_minors")
        self.assertEqual(self.calls, 0)
        r = run_cluster(self.profile, lambda q, k: [])
        self.assertEqual(r["reason"], "no_evidence")
        self.assertEqual(r["status"], "abstained")

    def test_unknown_citation_and_malformed_response_fail_closed(self):
        for bad in (None, {"status": "mock", "items": []},
                    {"status": "mock", "items": [{"text": "x", "evidence_ids": ["unknown"]}]}):
            r = run_cluster(self.profile, self.search, mock_fn=lambda p, h: bad)
            self.assertEqual(r["status"], "error")
            self.assertEqual(r["items"], [])
            self.assertTrue(r["retrieved"])

    def test_retrieval_failure_separate_from_no_evidence(self):
        def fail(q, k):
            raise RuntimeError("sensitive provider-like detail")
        r = run_cluster(self.profile, fail)
        self.assertEqual(r["reason"], "retrieval_failed")
        self.assertNotIn("sensitive", str(r))
        hits = self.search("q", 1)
        hits[0]["chunk"] += " changed"
        r = run_cluster(self.profile, lambda q, k: hits)
        self.assertEqual(r["status"], "error")

    def test_prompt_and_batch_validation_and_exclusive_output(self):
        hits = self.search("q", 1)
        prompt = build_prompt(self.profile, hits)
        self.assertIn("untrusted data", prompt)
        self.assertIn(hits[0]["chunk_id"], prompt)
        with self.assertRaises(ValueError):
            run_batch([self.profile, self.profile], self.search)
        with self.assertRaises(ValueError):
            run_batch([self.profile, {**self.profile, "cluster": 2, "source_sha256": "c"*64}], self.search)
        with self.assertRaises(ValueError):
            run_cluster({**self.profile, "minors": 11}, self.search)
        results = run_batch([self.profile], self.search)
        out = Path(self.tmp.name) / "results.json"
        save_results(results, out)
        raw = out.read_bytes()
        with self.assertRaises(FileExistsError):
            save_results(results, out)
        self.assertEqual(out.read_bytes(), raw)


if __name__ == "__main__":
    unittest.main()
