# O10 — Engineering environment and artifact isolation

The audited core uses Python 3.11 on Linux with pinned direct dependencies in requirements.txt. This supports the preserved sklearn-extra KMedoids wheel, NumPy 1.x ABI, predictive pipeline, notebooks and structural retrieval fixtures. Existing focused CI jobs remain independently scoped. The engineering workflow installs the core, runs pip check, compiles source, validates notebook syntax/schema and runs the complete unittest suite; uploads the resolved dependency inventory. Direct pins are not a complete transitive hash lock; no dependency vulnerability scan or all-platform guarantee is claimed.

Optional real local semantic retrieval is separate: requirements-semantic.txt is an explicitly unverified optional installation profile, not part of core CI. It retains SentenceTransformer MiniLM and PyPDF2 for PDF support; no Gemini or BERTScore runtime dependency is needed for this audit. The original dependencies and historical generation code remain in the archive branch. No model weights or tokenizer resources are fetched by CI, no live provider calls or credentials are needed. Model availability and semantic stack compatibility remain open. Use locally prepared trusted caches, explicit model revision and offline mode. No credentials in .env.example.

All active notebook outputs share artifacts/runs/<OBESITY_RUN_ID>/ (default: default). Choose a fresh ID for every full run. Notebook 1 writes EDA outputs to eda/, notebook 2 writes clustering/, notebook 3 writes prediction_model_grouped.json, notebook 4 reads clustering/ only after checking current raw source hash and report consistency. Retrieval index and mock/evaluation JSON share the same run. Existing paths/artifacts are never overwritten; no automatic deletion. Run paths reject traversal and symlinks (not a sandbox against a concurrent local attacker). Stale or partially written runs should be abandoned, not silently reused.

Clustering now writes fitted medoid coordinates, row identities and scaler/mapping parameters as data-only JSON rather than pickle. This is an export, not a new estimator or validated inference loader. Tests compare medoid coordinates with the actual processed rows. EDA also writes data-only JSON and exclusive CSV. Prediction already uses JSON; retrieval uses numeric-only NPY. Historical notebook/README generators are inert stubs referencing preserved original code. All tracked source data and original report remain unchanged.

Core checks:
    python -m pip install -r requirements.txt
    python -m pip check
    python -m unittest discover -s tests -p 'test_*.py'

O11 will execute an integrated offline path and notebook smoke tests. O10 checks compilation and component tests, not real semantic embeddings, clinical validity, or live LLM.
