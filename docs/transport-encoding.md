# Transport-mode representation sensitivity experiment

## Question

Does representing the nominal transportation category (MTRANS) with five one-hot indicators rather than an arbitrary numeric order alter the existing internal classification performance?

- Baseline E03: unchanged V1.1 Logistic Regression and ordinal transport encoding.
- Comparator E05: same model parameters, 14 underlying predictors, fixed category vocabulary, full one-hot indicators for MTRANS only (18 transformed columns).
- Both arms: identical source bytes, group-isolated holdout, five inner folds, train-only continuous scaling, no hyperparameter selection.
- Primary descriptive comparison: holdout ROC-AUC and inner CV mean ROC-AUC; secondary accuracy, balanced accuracy, precision, recall, F1 and average precision.

The previously inspected holdout is reused for sensitivity analysis, not fresh confirmatory testing. A performance increase is not necessary to justify nominal representation; a future adoption decision should consider both semantics and robustness. Full indicator encoding also changes the effective regularization geometry. No change to the default model, frozen V1.1 artifacts, clustering geometry or V2 comparator.

## Execute

```bash
python -m scripts.transport_encoding --output /tmp/obesity-transport-encoding.json
python -m unittest discover -s tests -p 'test_transport_encoding.py'
```

The experiment emits matched split identities, metrics and deltas to a new JSON file and the CI log. The engineering workflow publishes the result artifact. Only completed-run results should be reported. See [dataset definitions](dataset-definitions.md).
