import ast
import json
import tempfile
import unittest
from pathlib import Path

from scripts.runtime import run_directory, write_json, load_cluster_summaries

ROOT = Path(__file__).resolve().parents[1]


class RuntimeTests(unittest.TestCase):
    def test_run_id_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "scripts").mkdir()
            (root / "scripts/data_audit.py").touch()
            directory = run_directory(root, "test-01")
            self.assertEqual(directory, root / "artifacts/runs/test-01")
            self.assertEqual(directory, run_directory(root, "test-01"))
            for bad in ("../escape", "/tmp/escape", "", "a/b", ".", "a"*65):
                with self.assertRaises(ValueError):
                    run_directory(root, bad)
            output = directory / "data.json"
            write_json(output, {"a": 1})
            with self.assertRaises(FileExistsError):
                write_json(output, {"a": 2})
            self.assertEqual(json.loads(output.read_text()), {"a": 1})

    def test_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "scripts").mkdir()
            (root / "scripts/data_audit.py").touch()
            (root / "outside").mkdir()
            (root / "artifacts").symlink_to(root / "outside", target_is_directory=True)
            with self.assertRaises(ValueError):
                run_directory(root, "test")

    def test_cluster_source_binding(self):
        import hashlib
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.csv"
            source.write_bytes(b"fixture")
            h = hashlib.sha256(source.read_bytes()).hexdigest()
            profiles = [{"cluster": 0, "n": 2, "minors": 0, "summary": "Fixture", "source_sha256": h}]
            write_json(root / "cluster_summaries.json", profiles)
            write_json(root / "clustering_audit.json", {"source_sha256": h, "cluster_summaries": profiles,
                                                        "best_k": 1, "row_count": 2})
            self.assertEqual(load_cluster_summaries(root, source), profiles)
            source.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                load_cluster_summaries(root, source)

    def test_notebook_sources_compile_without_live_sdk_or_pickle(self):
        import nbformat
        for path in sorted((ROOT / "code").glob("*.ipynb")):
            notebook = nbformat.read(path, as_version=4)
            nbformat.validate(notebook)
            for cell in notebook.cells:
                if cell.cell_type != "code":
                    continue
                tree = ast.parse(cell.source)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.Import, ast.ImportFrom)):
                        names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                        self.assertFalse(any(n.split(".")[0] in {"pickle", "google", "dotenv", "bert_score"}
                                             for n in names), path.name)
                self.assertNotIn("generate_content(", cell.source)
                self.assertNotIn("nltk.download(", cell.source)
                self.assertNotIn("%pip", cell.source)


if __name__ == "__main__":
    unittest.main()
