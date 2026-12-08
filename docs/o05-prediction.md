# O05 — Prediction model and inference contract

The binary recorded obesity-label target, 14 predictors, fixed encodings, group-isolated split and LogisticRegression parameters are unchanged. No calibration, threshold optimization, new model, or prospective prediction claim.

- Train with the existing sklearn pipeline, treat nonconvergence as failure.
- Serialize fitted StandardScaler mean/scale, ordered LR coefficients/intercept, class order, category mappings, source SHA-256 and split row identities in new data-only JSON. No prediction pickle is needed. Exclusive creation protects prior artifacts. JSON metadata checks catch incompatible contracts, not maliciously forged model parameters; use trusted locally generated artifacts.
- Inference validates exact feature fields, category membership, finite values and encoded domains. Stable sigmoid and strict positive decision boundary reproduce sklearn predictions. The CI checks scores and labels for all 2,111 source rows (roundtrip equivalence, not model performance).
- Replace the misleading risk helper and feature-importance wording. No clinical risk categories, causal feature ranking, diagnosis or treatment recommendation.

Run from repository root with the scoped predictive CI dependencies:

    python -m unittest discover -s tests -p 'test_prediction_audit.py'
    python -m scripts.prediction_audit --output /tmp/obesity-prediction-model.json

Five regression tests check model equivalence, JSON reload, source identity, no overwrite, invalid input/artifact and decision tie. CLI fits existing model and verifies held-out roundtrip. O06 separately measures original versus corrected ML metrics. Model artifact carries row IDs and is not a patient-facing model or a calibrated probability. No paid API. Older pickle artifacts remain preserved; do not load untrusted pickle files.
