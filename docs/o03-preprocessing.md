# O03 — Leakage-free predictive preprocessing

O02 verified 2,111 source rows and 2,082 distinct 14-feature predictor groups. O03 keeps all rows, original binary target, fixed encoding (including the legacy nominal transportation order), and LogisticRegression parameters. It changes the invalid evaluation split/scaling, not the research question or ML algorithm.

- Notebook 1 full-cohort scaling is explicitly limited to descriptive clustering and EDA; validated raw rows and file-bound IDs are retained in its output.
- Notebook 3 reads validated raw data independently. Group IDs are derived from all 14 typed predictor values, not outcomes or BMI. An approximate 80/20 holdout is the first deterministic StratifiedGroupKFold split (5 folds, seed 42). Five inner stratified group folds are built within training data. Exact group overlap is rejected.
- The scikit-learn Pipeline fits StandardScaler only on the relevant training partition. Categorical fixed encodings preserve baseline order. Test and validation data are transformed without fitting.
- A new exclusive prediction_model_grouped.pkl contains the coupled pipeline and split identities, not the historical model or clustering scaler. The helper reports an uncalibrated classification score; arbitrary clinical risk thresholds are retired. Trusted local pickle only.
- The historical generator is disabled to prevent silently restoring the invalid notebooks. It remains preserved on the archive branch.

The new split will not be identical to the baseline random split. O06 will independently quantify both original and corrected evaluation results, including overlap and metric differences. Exact grouping does not establish independence from synthetic parent records or external validity. No change to KMedoids distance/encoding or LLM model; no paid API. O04 still needs to bind clustering/raw join by row identity.

CI runs actual-data split and scaler tests with a scoped Python 3.12 / sklearn 1.5.2 environment. This is not a full notebook/RAG execution or complete environment lock; final dependency resolution is O10.
