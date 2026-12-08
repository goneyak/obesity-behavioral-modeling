import csv
import io
import tempfile
import unittest
from pathlib import Path

from scripts.data_audit import (
    COLUMNS, FEATURES, DataContractError, audit, read_dataset, feature_key,
)

ROOT = Path(__file__).resolve().parents[1]
ROW = ["21", "Female", "1.62", "64", "no", "no", "2", "3", "no", "no",
       "2", "yes", "0", "1", "Sometimes", "Public_Transportation", "Normal_Weight"]


class DataAuditTests(unittest.TestCase):
    def fixture(self, root, rows, header=COLUMNS):
        p = Path(root) / "fixture.csv"
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
        p.write_bytes(stream.getvalue().encode())
        return p

    def test_actual_source_counts(self):
        data = read_dataset(ROOT / "data/obesity.csv")
        report = audit(data)
        self.assertEqual((report["row_count"], report["column_count"], report["predictor_count"]), (2111, 17, 14))
        self.assertEqual(report["missing_values"], 0)
        self.assertEqual(report["binary_label_counts"], {"obese": 972, "nonobese": 1139})
        self.assertEqual(report["full_row_duplicates"]["excess_rows"], 24)
        self.assertEqual(report["full_row_duplicates"]["duplicate_groups"], 9)
        self.assertEqual(report["predictor_duplicates"]["excess_rows"], 29)
        self.assertEqual(report["predictor_duplicates"]["duplicate_groups"], 14)
        self.assertEqual(report["predictor_duplicates"]["rows_in_duplicate_groups"], 43)
        self.assertEqual(report["predictor_duplicates"]["conflicting_binary_groups"], 0)
        self.assertEqual(sum(report["bmi_30_disagreement"].values()), 6)
        self.assertEqual(len({r["row_id"] for r in data.rows}), 2111)
        self.assertNotIn("Height", FEATURES)
        self.assertNotIn("Weight", FEATURES)
        self.assertNotIn("NObeyesdad", FEATURES)

    def test_row_ids_bind_file_version_and_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self.fixture(tmp, [ROW, ROW])
            first = read_dataset(p)
            self.assertEqual(first, read_dataset(p))
            self.assertNotEqual(first.rows[0]["row_id"], first.rows[1]["row_id"])
            self.assertEqual(feature_key(first.rows[0]), feature_key(first.rows[1]))
            p.write_bytes(p.read_bytes().replace(b"21,", b"21.0,", 1))
            second = read_dataset(p)
            self.assertNotEqual(first.sha256, second.sha256)
            self.assertNotEqual(first.rows[0]["row_id"], second.rows[0]["row_id"])
            self.assertEqual(feature_key(first.rows[0]), feature_key(second.rows[0]))

    def test_numeric_equivalence_and_conflicting_labels_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            second = ROW.copy()
            second[0] = "21.0"
            second[-1] = "Obesity_Type_I"
            report = audit(read_dataset(self.fixture(tmp, [ROW, second])))
            self.assertEqual(report["full_row_duplicates"]["excess_rows"], 0)
            self.assertEqual(report["predictor_duplicates"]["excess_rows"], 1)
            self.assertEqual(report["predictor_duplicates"]["conflicting_binary_groups"], 1)
            self.assertEqual(report["bmi_30_disagreement"]["bmi_lt_30_label_obese"], 1)

    def test_invalid_schema_and_empty_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            for rows, header in (([ROW], COLUMNS[::-1]), ([], COLUMNS), ([ROW[:-1]], COLUMNS)):
                with self.subTest(rows=rows, header=header):
                    with self.assertRaises(DataContractError):
                        read_dataset(self.fixture(tmp, rows, header))

    def test_missing_nonfinite_and_unknown_categories_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            for index, value in ((0, ""), (0, "NaN"), (2, "0"), (3, "inf"),
                                 (6, "4"), (15, "Unknown"), (16, "UNKNOWN")):
                with self.subTest(index=index, value=value):
                    row = ROW.copy()
                    row[index] = value
                    with self.assertRaises(DataContractError):
                        read_dataset(self.fixture(tmp, [row]))

    def test_source_not_mutated(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self.fixture(tmp, [ROW])
            original = p.read_bytes()
            audit(read_dataset(p))
            self.assertEqual(original, p.read_bytes())


if __name__ == "__main__":
    unittest.main()
