# O06 — Independent ML evaluation

Preserve the original dataset, fixed 14-feature encoding, binary recorded label and LogisticRegression hyperparameters. Recompute the historical Notebook 1/3 behavior directly from raw data, not by fitting reported scores. E01 is a deliberately invalid historical reference; never use it as a valid estimate.

| Experiment | Scaling | Split | Model |
| --- | --- | --- | --- |
| E01 | Fit on all rows before splitting | Original stratified 80/20 seed 42, default stratified five-fold CV | Original LR |
| E02 | Fit inside each training fold | Identical train/test and inner folds to E01 | Original LR |
| E03 | Fit inside each training fold | O03 stratified exact-predictor-group five-fold outer/inner splits | Original LR |
| E04 | None | Identical partitions to E03 | Majority-class diagnostic baseline |

Metrics: accuracy, balanced accuracy, precision, recall, F1 (positive recorded obesity label), ROC-AUC, average precision, confusion matrix. Record split sizes, positive counts, exact duplicate group overlap and affected rows for holdout and every CV fold. CV reports mean and population SD of five fold AUCs, not a confidence interval. E01 versus E02 is paired on identical test rows and isolates scaling change. E02 versus E03 changes test membership and grouping; score differences cannot be attributed solely to duplicates. E04 is a comparator, not a replacement model.

Run from repository root in scoped predictive CI environment:

    python -m unittest discover -s tests -p 'test_ml_evaluation.py'
    python -m scripts.ml_evaluation --output /tmp/obesity-o06-evaluation.json

The output is exclusive-create JSON with source SHA-256, dependency versions and metrics; CI uploads the artifact and prints a compact O06_RESULT record. Exact numerical results should be cited from a completed run, not predicted. The original PDF, data and earlier model artifacts are unchanged. No paid API. No clinical risk or causality claim; synthetic-parent correlations and external validation remain unresolved.
