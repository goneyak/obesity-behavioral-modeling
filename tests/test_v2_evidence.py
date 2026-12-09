import copy
import tempfile
import unittest
from pathlib import Path

from scripts.offline_fixture import fixture_spans
from v2.evidence import ROOT, LEGACY_PATH, load_registry, validate_registry, build_engineering_corpus


class EvidenceRegistryTests(unittest.TestCase):
    def setUp(self):
        self.registry = load_registry()

    def test_registry_only_candidates_and_legacy(self):
        self.assertEqual(len(self.registry["sources"]), 7)
        self.assertEqual(sum(s["status"] == "candidate" for s in self.registry["sources"]), 6)
        self.assertEqual(sum(s["status"] == "engineering_only" for s in self.registry["sources"]), 1)

    def test_candidate_cannot_self_authorize(self):
        for patch in ({"status": "approved"}, {"local_path": "data/new.txt"},
                      {"url": "http://example.org"}, {"publication_date": "2027-01-01"}):
            bad = copy.deepcopy(self.registry)
            bad["sources"][1].update(patch)
            with self.assertRaises(ValueError):
                validate_registry(bad)
        bad = copy.deepcopy(self.registry)
        bad["sources"].append(bad["sources"][1])
        with self.assertRaises(ValueError):
            validate_registry(bad)

    def test_actual_corpus_annotations_are_not_clinical_labels(self):
        result = build_engineering_corpus(ROOT, self.registry, fixture_spans())
        self.assertFalse(result["clinical_corpus_approved"])
        self.assertFalse(result["semantic_evaluation_approved"])
        self.assertEqual(len(result["annotations"]), len(result["corpus"]["chunks"]))
        self.assertEqual([a["chunk_id"] for a in result["annotations"]],
                         [c["chunk_id"] for c in result["corpus"]["chunks"]])
        for a in result["annotations"]:
            self.assertIsNone(a["evidence_grade"])
            self.assertIsNone(a["recommendation_strength"])
            self.assertIsNone(a["recommendation_id"])
            self.assertEqual(set(a["applicability"].values()), {"not_assessed"})
            self.assertEqual(a["allowed_use"], "engineering_only")
        self.assertEqual(result, build_engineering_corpus(ROOT, self.registry, fixture_spans()))

    def test_tampered_or_extra_source_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / LEGACY_PATH
            path.parent.mkdir(parents=True)
            path.write_bytes(b"modified")
            with self.assertRaises(ValueError):
                build_engineering_corpus(tmp, self.registry, fixture_spans())
            path.write_bytes((ROOT / LEGACY_PATH).read_bytes())
            (path.parent / "unapproved.txt").write_text("Unapproved")
            with self.assertRaises(ValueError):
                build_engineering_corpus(tmp, self.registry, fixture_spans())


if __name__ == "__main__":
    unittest.main()
