import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class DocumentationTests(unittest.TestCase):
    def test_local_links_and_audit_inventory(self):
        for path in [ROOT / "README.md", ROOT / "docs/o12-final-audit.md"]:
            content = path.read_text(encoding="utf-8")
            for link in re.findall(r"\[[^\]]+\]\(([^)\s]+)\)", content):
                if link.startswith(("https://", "http://", "#")):
                    continue
                target = link.split("#", 1)[0]
                self.assertTrue((path.parent / target).exists(), (path.name, link))
        for n in range(1, 13):
            self.assertEqual(len(list((ROOT / "docs").glob(f"o{n:02d}-*.md"))), 1)

    def test_original_inputs_unchanged(self):
        import hashlib
        expected = {
            "data/obesity.csv": "faead200ffa331fb9afca744348d5e8794389dca",
            "data/guidelines/obesity_management_guidelines.txt": "9d0a1ad5676446535540dcbd63f934837cceba29",
            "doc/project_report.pdf": "4c1327bfd661f83c605bc7d125471ab16f3806b7",
        }
        for path, digest in expected.items():
            raw = (ROOT / path).read_bytes()
            blob = b"blob " + str(len(raw)).encode() + b"\0" + raw
            self.assertEqual(hashlib.sha1(blob).hexdigest(), digest, path)


if __name__ == "__main__":
    unittest.main()
