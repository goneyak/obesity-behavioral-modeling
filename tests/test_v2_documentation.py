import hashlib
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class V2DocumentationTests(unittest.TestCase):
    def test_baseline_blobs_unchanged(self):
        frozen = json.loads((ROOT / "docs/v2/v1.1-blob-inventory.json").read_text())
        self.assertGreater(len(frozen), 30)
        for path, expected in frozen.items():
            raw = (ROOT / path).read_bytes()
            blob = b"blob " + str(len(raw)).encode() + b"\0" + raw
            self.assertEqual(hashlib.sha1(blob).hexdigest(), expected, path)

    def test_documentation_links(self):
        for path in [ROOT / "README.md", ROOT / "docs/v2/p07-finalization.md"]:
            for link in re.findall(r"\[[^\]]+\]\(([^)\s]+)\)", path.read_text()):
                if not link.startswith(("http://", "https://", "#")):
                    self.assertTrue((path.parent / link.split("#")[0]).exists(), link)

    def test_no_clinical_source_or_heldout_cases_added(self):
        registry = json.loads((ROOT / "v2/evidence/source_registry.json").read_text())
        self.assertEqual(sum(s["status"] == "candidate" for s in registry["sources"]), 6)
        self.assertEqual(sum(s["status"] == "engineering_only" for s in registry["sources"]), 1)
        self.assertEqual(sorted(p.name for p in (ROOT / "v2/fixtures").glob("*.json")), ["development.json"])
        self.assertEqual(len(json.loads((ROOT / "v2/fixtures/development.json").read_text())), 10)


if __name__ == "__main__":
    unittest.main()
