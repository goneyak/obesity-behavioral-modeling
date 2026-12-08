# O02 — Raw data integrity audit

Source: unchanged Git blob faead200ffa331fb9afca744348d5e8794389dca, baseline a6d684f. All 263,646 bytes returned by the repository file reader were inspected with a separate JavaScript calculation; no report metrics were used. The new Python standard-library audit independently recomputes the same findings in CI. Source SHA-256 is calculated from actual bytes by the script, not inferred from the Git blob ID.

## Observed source inventory

| Item | Count |
| --- | ---: |
| Rows | 2,111 |
| Columns | 17 (16 predictors/measurements plus target) |
| Existing model predictor columns | 14 (exclude Height, Weight and target) |
| Missing cells | 0 |
| Nonfinite numeric cells | 0 |
| Obese target classes combined | 972 |
| Other target classes combined | 1,139 |

| Label | Count | Observed BMI min–max (rounded) |
| --- | ---: | --- |
| Insufficient_Weight | 272 | 13.00–19.08 |
| Normal_Weight | 287 | 18.49–24.91 |
| Overweight_Level_I | 290 | 22.83–28.77 |
| Overweight_Level_II | 290 | 25.71–30.36 |
| Obesity_Type_I | 351 | 29.91–35.17 |
| Obesity_Type_II | 297 | 34.05–39.79 |
| Obesity_Type_III | 324 | 36.77–50.81 |

Age 14–61, Height 1.45–1.98, Weight 39–173; questionnaire ranges FCVC 1–3, NCP 1–4, CH2O 1–3, FAF 0–3, TUE 0–2. Fractional values are retained. CALC=Always has one row; Bike 7, Motorbike 11, SMOKE=yes 44. Rare values may not appear in every split; they are not automatically dropped or combined. Questionnaire scores and physical units require source documentation; do not infer clinical time or volume precisely from encoded categories.

## Duplicate and split risks

| Equality key | Unique | Duplicate groups | Rows in groups | Excess rows | Conflicting binary groups |
| --- | ---: | ---: | ---: | ---: | ---: |
| All 17 columns | 2087 | 9 | 33 | 24 | 0 |
| 14 model predictors | 2082 | 14 | 43 | 29 | 0 |
| All non-target columns | 2087 | 9 | 33 | 24 | 0 |

Equality is typed (numeric equivalent spellings compare equal); excess rows = total minus unique keys. Largest group contains 15 rows. No conflicting seven-class groups in these exact-match groups. Identical predictor groups may span random train/test or CV splits; actual overlap and its effect are O03/O06 tasks. Preserve raw rows; isolate identical predictor groups in the corrected evaluation, and report legacy random split separately. Exact grouping does not resolve near-duplicate or synthetic-parent leakage.

## Target interpretation and source limits

Six rows disagree with a descriptive BMI >=30 split: 4 BMI >=30 but non-obese label, 2 BMI <30 but obese label. This is not evidence of six incorrect labels, especially with minors in the data and unverified original label rules. No relabeling, new target, or threshold changes. The model predicts recorded cross-sectional label membership, not prospective disease risk.

README cites UCI and reports about 77% synthetic records. The actual CSV has no original/synthetic indicator or parent identifier; individual provenance and exact fraction cannot be independently recovered from this schema. No claim of real-population or externally validated performance. Source license/metadata and dataset creation rules remain a separate provenance check.

## Reproduce

```bash
python scripts/data_audit.py
python -m unittest discover -s tests -p 'test_data_audit.py'
```

The read-only loader validates exact schema, required categories, finite numeric values and encoded questionnaire domains. It reports source SHA-256 and assigns file-version-bound row IDs. It never mutates the source or deletes rows. Optional --output writes a new JSON file exclusively. Tests include actual-source counts, malformed fixtures, duplicate grouping and identity. CI runs on Python 3.12 with no third-party dependencies.

O02 does not alter existing notebooks or model artifacts; O03 will integrate this contract into preprocessing and separate the full-cohort descriptive clustering path from train-fold-only predictive scaling. No paid API or model change.
