import tempfile
import unittest
from pathlib import Path

from scripts.offline_fixture import FixtureEmbedder, FIXTURE_REVISION, fixture_spans
from scripts.rag_retrieval import build_corpus, build_index, load_index
from scripts.integration import ROOT, run


class IntegrationTests(unittest.TestCase):
    def test_fixture_index_cannot_be_loaded_as_semantic(self):
        corpus = build_corpus(ROOT / "data/guidelines", fixture_spans())
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fixture"
            build_index(corpus, FixtureEmbedder(), FIXTURE_REVISION, path, mode="structural_fixture")
            with self.assertRaises(ValueError):
                load_index(path, corpus, FIXTURE_REVISION)
            manifest, _ = load_index(path, corpus, FIXTURE_REVISION, mode="structural_fixture")
            self.assertEqual(manifest["embedding_model"], "hash-vector-fixture")

    def test_exclusive_run(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileExistsError):
                run(ROOT, Path(temp))


if __name__ == "__main__":
    unittest.main()
