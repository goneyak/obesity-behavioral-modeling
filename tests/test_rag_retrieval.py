import tempfile
import unittest
from pathlib import Path

import numpy as np
from nltk.tokenize import PunktSentenceTokenizer

from scripts.rag_retrieval import (
    build_corpus, build_index, chunk_text, load_index, retrieve,
    sha256, SOURCE_STATUS, MODEL_ID,
)

ROOT = Path(__file__).resolve().parents[1]
REV = "a" * 40
# Deliberately use local untrained Punkt in structural tests; not the
# production trained English tokenizer or a model performance test.
spans = PunktSentenceTokenizer().span_tokenize


class FakeEmbedder:
    def encode(self, texts, **kwargs):
        vectors = []
        for text in texts:
            vector = np.array([1., 1. if "activity" in text.lower() else 0., 0.5])
            vectors.append(vector / np.linalg.norm(vector))
        return np.asarray(vectors)


class RetrievalTests(unittest.TestCase):
    def test_actual_corpus_exact_offsets_and_coverage(self):
        corpus = build_corpus(ROOT / "data/guidelines", spans)
        self.assertEqual(len(corpus["sources"]), 1)
        path = ROOT / "data/guidelines" / corpus["sources"][0]["source"]
        raw = path.read_bytes()
        text = raw.decode("utf-8")
        covered = set()
        self.assertTrue(corpus["chunks"])
        for c in corpus["chunks"]:
            self.assertEqual(c["source_sha256"], sha256(raw))
            self.assertEqual(c["chunk"], text[c["start_char"]:c["end_char"]])
            self.assertEqual(c["text_sha256"], sha256(c["chunk"].encode()))
            self.assertEqual(c["source_status"], SOURCE_STATUS)
            self.assertIsNone(c["page"])
            covered.update(range(c["start_char"], c["end_char"]))
        self.assertTrue(all(i in covered for i, ch in enumerate(text) if not ch.isspace()))
        self.assertEqual(corpus, build_corpus(ROOT / "data/guidelines", spans))

    def test_short_qualifier_and_section_boundaries(self):
        text = "## A\nUse caution.\n- Not for minors.\n- No.\n\n## B\nOther text.\n"
        chunks = chunk_text(text, "example.txt", sha256(text.encode()), None, spans)
        self.assertTrue(any("Not for minors." in c["chunk"] for c in chunks))
        self.assertTrue(any("- No." in c["chunk"] for c in chunks))
        self.assertFalse(any("## A" in c["chunk"] and "## B" in c["chunk"] for c in chunks))
        self.assertEqual({c["section"] for c in chunks}, {"## A", "## B"})

    def test_real_corpus_index_and_retrieval_with_mock(self):
        corpus = build_corpus(ROOT / "data/guidelines", spans)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "index"
            model = FakeEmbedder()
            manifest, vectors = build_index(corpus, model, REV, out)
            self.assertEqual(manifest["embedding_model"], MODEL_ID)
            loaded, saved = load_index(out, corpus, REV)
            np.testing.assert_array_equal(vectors, saved)
            hits = retrieve("activity", 5, loaded, saved, model)
            self.assertEqual(len(hits), 5)
            self.assertEqual([h["rank"] for h in hits], list(range(1, 6)))
            self.assertEqual(hits, retrieve("activity", 5, loaded, saved, model))
            self.assertTrue(all(a["score"] >= b["score"] for a, b in zip(hits, hits[1:])))
            self.assertTrue(all(h["chunk_id"] in {c["chunk_id"] for c in corpus["chunks"]} for h in hits))
            with self.assertRaises(FileExistsError):
                build_index(corpus, model, REV, out)
            with self.assertRaises(ValueError):
                load_index(out, corpus, "b"*40)
            with self.assertRaises(ValueError):
                load_index(out, {**corpus, "chunks": []}, REV)
            (out / "vectors.npy").write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                load_index(out, corpus, REV)

    def test_validation_and_ties(self):
        class Same:
            def encode(self, texts, **kwargs):
                return np.tile([1., 0.], (len(texts), 1))
        class Invalid:
            def encode(self, texts, **kwargs):
                return np.tile([np.nan, 0.], (len(texts), 1))
        corpus = build_corpus(ROOT / "data/guidelines", spans)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "index"
            m, v = build_index(corpus, Same(), REV, out)
            hits = retrieve("query", 2, m, v, Same())
            self.assertEqual([h["chunk_id"] for h in hits], [c["chunk_id"] for c in corpus["chunks"][:2]])
            for q, k in [("", 2), ("q", 0), ("q", True)]:
                with self.assertRaises(ValueError):
                    retrieve(q, k, m, v, Same())
            with self.assertRaises(ValueError):
                retrieve("q", 2, m, v, Invalid())
            with self.assertRaises(ValueError):
                build_index(corpus, Same(), "main", Path(tmp) / "other")
            with self.assertRaises(ValueError):
                build_index(corpus, Invalid(), REV, Path(tmp) / "invalid")


if __name__ == "__main__":
    unittest.main()
