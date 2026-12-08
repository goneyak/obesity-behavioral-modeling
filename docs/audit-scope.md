# Obesity RAG audit scope (owner-approved)

Approved 2026-12-08. Goal: independently audit and improve existing research code, correctness, reproducibility and portfolio evidence without creating a new research project.

| Change | Authority |
| --- | --- |
| Code bugs and security | Autonomous |
| Data leakage and statistical errors | Autonomous |
| Refactoring and tests | Autonomous |
| Recompute existing results | Autonomous; preserve baseline |
| ML model replacement | Prior owner review |
| LLM model replacement | Prior owner review |
| Substantive research methodology changes | Prior owner review |
| Paid API execution | Excluded |

Do not acquire new medical datasets, fine-tune models, build knowledge graphs/new ontologies, new UI or cloud infrastructure, or change the research objective. Existing data/model outputs must be preserved in a baseline branch; new outputs isolated. Model and prompt fixes for correctness/safety do not authorize changing the model family/version or research question. Fix clearly invalid statistics without disguising changes in metrics; proposals for alternative clustering distance/encoding, target or evaluation design must distinguish correctness fixes from research redesign. If original model/dependency is unavailable, record the blocker rather than silently replace it. No live paid Gemini calls; use controlled mocks. Do not treat BERTScore as clinical validity or cross-sectional classification as prospective risk.

| ID | Work |
| --- | --- |
| O01 | Inventory, baseline and defect register |
| O02 | Raw data integrity and source contract |
| O03 | Preprocessing and leakage |
| O04 | Clustering implementation and validation |
| O05 | Prediction implementation and inference |
| O06 | Independent ML evaluation and result comparison |
| O07 | Guideline corpus and retrieval integrity |
| O08 | LLM generation contract and offline safety |
| O09 | Existing evaluation implementation and limits |
| O10 | Reproducibility, security, refactoring, tests |
| O11 | Local integration and execution evidence |
| O12 | Final documentation, portfolio and residual risks |

Merge only after relevant checks pass. Record the exact commit, tests, remaining uncertainties and any owner-review requirements. Engineering acceptance is not clinical approval. See [O01 inventory and findings](o01-baseline-audit.md).
