# O04 — Descriptive clustering audit

The existing KMedoids algorithm, Euclidean distance, heuristic initialization, alternate method, seed 42, k=4–10, 300/500 iterations and sampled silhouette selection are preserved. No Gower distance, one-hot encoding, model replacement or new cluster count search is authorized. Full-cohort scaling here is descriptive, not predictive.

- Recompute the original feature matrix from validated raw CSV with shared fixed encoding. No positional join or reliance on stale processed_data.csv. Assignments use file-bound row IDs; joins reject missing, duplicate, or extra identities.
- Record every candidate's cluster counts, iterations, inertia, warnings and sampled silhouette. Invalid/nonconverged candidates cannot win; if none are valid or final refit fails, stop. Record full-cohort silhouette and selection/refit adjusted Rand index, not as independent or resampling validation.
- Report all seven label counts, dominant-label ties, minor counts, source digest and descriptive means. Remove unverified physical units for questionnaire scores. Cluster summaries are aggregate observations, not patient profiles or treatment effects.
- Write new run outputs into an exclusive directory. Notebook 4's input path points to the new summary file, but do not execute Notebook 4: it still contains provider calls until O08. The original artifacts and archive remain unchanged.

Run from repository root using the scoped CI environment (Python 3.11, NumPy 1.26.4, pandas 2.2.3, SciPy 1.13.1, sklearn 1.5.2, sklearn-extra 0.3.0):

    python -m unittest discover -s tests -p 'test_clustering_audit.py'
    python -m scripts.clustering_audit --output-dir artifacts/o04-clustering

Python 3.11 is used for the legacy sklearn-extra wheel, not as a model change. Final environment lock is O10. Actual-source CI calculates k, silhouette and cluster sizes; do not assert numbers until the run is inspected. The original nominal transportation coding is a methodology limitation; changing it needs separate review. Clinical interpretation and true resampling stability belong to later research design. No paid API.
