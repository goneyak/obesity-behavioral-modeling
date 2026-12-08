"""Strict, read-only audit of the existing obesity CSV. Standard library only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

COLUMNS = (
    "Age", "Gender", "Height", "Weight", "CALC", "FAVC", "FCVC",
    "NCP", "SCC", "SMOKE", "CH2O", "family_history_with_overweight",
    "FAF", "TUE", "CAEC", "MTRANS", "NObeyesdad",
)
TARGET = "NObeyesdad"
FEATURES = tuple(c for c in COLUMNS if c not in {"Height", "Weight", TARGET})
NUMERIC = ("Age", "Height", "Weight", "FCVC", "NCP", "CH2O", "FAF", "TUE")
LABELS = (
    "Insufficient_Weight", "Normal_Weight", "Overweight_Level_I",
    "Overweight_Level_II", "Obesity_Type_I", "Obesity_Type_II", "Obesity_Type_III",
)
OBESE_LABELS = frozenset(LABELS[-3:])
BINARY = ("no", "yes")
FREQUENCY = ("no", "Sometimes", "Frequently", "Always")
CATEGORIES = {
    "Gender": ("Female", "Male"), "CALC": FREQUENCY, "FAVC": BINARY,
    "SCC": BINARY, "SMOKE": BINARY, "family_history_with_overweight": BINARY,
    "CAEC": FREQUENCY,
    "MTRANS": ("Automobile", "Bike", "Motorbike", "Public_Transportation", "Walking"),
    TARGET: LABELS,
}
# Only encoded questionnaire domain bounds. Age/height/weight must be positive;
# observed extrema are reported, not hard-coded as future inclusion criteria.
SCORE_BOUNDS = {"FCVC": (1, 3), "NCP": (1, 4), "CH2O": (1, 3),
                "FAF": (0, 3), "TUE": (0, 2)}


class DataContractError(ValueError):
    pass


@dataclass(frozen=True)
class Dataset:
    sha256: str
    rows: tuple[dict, ...]


def feature_key(row, columns=FEATURES):
    """Typed equality for grouping (including numerically equivalent spellings)."""
    return tuple(row[c] for c in columns)


def read_dataset(path: Path) -> Dataset:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        reader = csv.reader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True)
        if tuple(next(reader, ())) != COLUMNS:
            raise DataContractError("Unexpected CSV header or column order")
        result = []
        for index, values in enumerate(reader, start=1):
            if len(values) != len(COLUMNS):
                raise DataContractError(f"Row {index}: incorrect field count")
            row = {}
            for name, value in zip(COLUMNS, values):
                if not value.strip():
                    raise DataContractError(f"Row {index}: missing {name}")
                if name in NUMERIC:
                    try:
                        number = float(value)
                    except ValueError:
                        raise DataContractError(f"Row {index}: invalid numeric {name}") from None
                    if not math.isfinite(number):
                        raise DataContractError(f"Row {index}: non-finite {name}")
                    if name in ("Age", "Height", "Weight") and number <= 0:
                        raise DataContractError(f"Row {index}: nonpositive {name}")
                    if name in SCORE_BOUNDS:
                        low, high = SCORE_BOUNDS[name]
                        if not low <= number <= high:
                            raise DataContractError(f"Row {index}: outside encoded domain {name}")
                    row[name] = number
                else:
                    if value not in CATEGORIES[name]:
                        raise DataContractError(f"Row {index}: unknown category {name}")
                    row[name] = value
            # Source-bound positional identifier, not patient identity. The same
            # file always yields the same IDs; any byte change invalidates them.
            row["row_id"] = f"{digest}:{index}"
            result.append(row)
    except (UnicodeError, csv.Error) as exc:
        raise DataContractError("Invalid UTF-8 CSV") from exc
    if not result:
        raise DataContractError("No data records")
    return Dataset(digest, tuple(result))


def duplicate_summary(rows, columns):
    groups = defaultdict(list)
    for row in rows:
        groups[feature_key(row, columns)].append(row)
    repeated = [g for g in groups.values() if len(g) > 1]
    return {
        "unique": len(groups),
        "duplicate_groups": len(repeated),
        "excess_rows": len(rows) - len(groups),
        "rows_in_duplicate_groups": sum(map(len, repeated)),
        "largest_group": max(map(len, groups.values())),
        "conflicting_7_class_groups": sum(len({r[TARGET] for r in g}) > 1 for g in repeated),
        "conflicting_binary_groups": sum(len({r[TARGET] in OBESE_LABELS for r in g}) > 1 for g in repeated),
    }


def audit(dataset: Dataset):
    rows = dataset.rows
    by_label = defaultdict(list)
    bmi_disagreement = Counter({"bmi_ge_30_label_nonobese": 0, "bmi_lt_30_label_obese": 0})
    for row in rows:
        bmi = row["Weight"] / row["Height"] ** 2
        by_label[row[TARGET]].append(bmi)
        obese = row[TARGET] in OBESE_LABELS
        if bmi >= 30 and not obese:
            bmi_disagreement["bmi_ge_30_label_nonobese"] += 1
        elif bmi < 30 and obese:
            bmi_disagreement["bmi_lt_30_label_obese"] += 1
    return {
        "source_sha256": dataset.sha256,
        "row_count": len(rows), "column_count": len(COLUMNS),
        "predictor_count": len(FEATURES),
        "missing_values": 0, "invalid_values": 0,
        "numeric_ranges": {c: {"min": min(r[c] for r in rows),
                                "max": max(r[c] for r in rows)} for c in NUMERIC},
        "category_counts": {c: dict(sorted(Counter(r[c] for r in rows).items()))
                            for c in CATEGORIES},
        "binary_label_counts": {
            "obese": sum(r[TARGET] in OBESE_LABELS for r in rows),
            "nonobese": sum(r[TARGET] not in OBESE_LABELS for r in rows),
        },
        "full_row_duplicates": duplicate_summary(rows, COLUMNS),
        "predictor_duplicates": duplicate_summary(rows, FEATURES),
        "non_target_duplicates": duplicate_summary(rows, tuple(c for c in COLUMNS if c != TARGET)),
        "bmi_by_label": {k: {"n": len(v), "min": min(v), "max": max(v)}
                         for k, v in sorted(by_label.items())},
        "bmi_30_disagreement": dict(bmi_disagreement),
        "record_origin_indicator_present": False,
        "notes": [
            "Read-only audit; no deduplication, imputation, relabeling or filtering.",
            "BMI >=30 comparison is descriptive, not a clinical label adjudication.",
            "Source row IDs are file-version-bound; they are not patient identifiers.",
            "No original/synthetic membership or SMOTE family identifier in schema.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).resolve().parents[1] / "data/obesity.csv")
    parser.add_argument("--output", type=Path, help="New JSON report path; never overwrite")
    args = parser.parse_args()
    report = json.dumps(audit(read_dataset(args.input)), indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as file:
            file.write(report)
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
