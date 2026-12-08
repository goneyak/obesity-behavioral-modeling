import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.clustering_audit import prepare_clustering, attach_clusters, summarize, run, KS
from scripts.prediction_preprocessing import FEATURES, CONTINUOUS

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/obesity.csv"


class ClusteringAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.digest, cls.raw, cls.processed, cls.scaler = prepare_clustering(SOURCE)

    def test_original_features_and_descriptive_scaling(self):
        self.assertEqual(self.processed[FEATURES].shape, (2111, 14))
        self.assertTrue(self.processed.row_id.is_unique)
        np.testing.assert_allclose(self.processed[CONTINUOUS].mean(), 0, atol=1e-12)
        np.testing.assert_allclose(self.scaler.mean_, self.raw[CONTINUOUS].mean())

    def test_reordered_assignment_join_is_identity_based(self):
        raw = self.raw.iloc[:3].copy()
        assignments = pd.DataFrame({"row_id": raw.row_id, "cluster": [0, 1, 2]})
        result = attach_clusters(raw, assignments.iloc[::-1])
        self.assertEqual(result.cluster.tolist(), [0, 1, 2])
        for invalid in (assignments.iloc[:2], pd.concat([assignments, assignments.iloc[:1]]),
                        assignments.assign(row_id=["bad", *assignments.row_id.iloc[1:]]),
                        assignments.assign(cluster=[0, -1, 2])):
            with self.assertRaises(ValueError):
                attach_clusters(raw, invalid)

    def test_summary_counts_and_no_unverified_units(self):
        assignments = pd.DataFrame({"row_id": self.raw.row_id, "cluster": (self.raw.Age >= 18).astype(int)})
        _, summaries = summarize(self.raw, assignments, self.digest)
        self.assertEqual(sum(s["n"] for s in summaries), 2111)
        self.assertEqual(sum(s["minors"] for s in summaries), int((self.raw.Age < 18).sum()))
        for s in summaries:
            self.assertEqual(sum(s["label_counts"].values()), s["n"])
            self.assertEqual(s["source_sha256"], self.digest)
            self.assertNotIn("L/day", s["summary"])
            self.assertNotIn("hr/day", s["summary"])

    def test_actual_dataset_clustering_and_exclusive_output(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "new-run"
            result = run(SOURCE, out)
            self.assertEqual([r["k"] for r in result["selection"]], list(KS))
            self.assertTrue(result["final"]["valid"])
            self.assertEqual(sum(result["final"]["cluster_counts"]), 2111)
            self.assertEqual(len(result["final"]["cluster_counts"]), result["best_k"])
            self.assertEqual(sum(s["n"] for s in result["cluster_summaries"]), 2111)
            artifact = json.loads((out / "cluster_model.json").read_text())
            self.assertEqual(artifact["n_clusters"], result["best_k"])
            self.assertEqual(len(artifact["medoid_row_ids"]), result["best_k"])
            self.assertEqual(artifact["source_sha256"], self.digest)
            centers = np.asarray(artifact["cluster_centers"])
            self.assertEqual(centers.shape, (result["best_k"], 14))
            expected = self.processed.set_index("row_id").loc[artifact["medoid_row_ids"], FEATURES].to_numpy()
            np.testing.assert_allclose(centers, expected)
            self.assertFalse((out / "cluster_model.pkl").exists())
            self.assertTrue((out / "clustering_audit.json").is_file())
            original = (out / "clustering_audit.json").read_bytes()
            with self.assertRaises(FileExistsError):
                run(SOURCE, out)
            self.assertEqual(original, (out / "clustering_audit.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
