# O01 — Audit charter and baseline inventory

Date: 2026-12-08. Owner-approved boundaries: see [scope](audit-scope.md).

Baseline: [a6d684f](https://github.com/goneyak/rag-llm-obesity/tree/a6d684f0d4a2ee25ed4c753d9322275c68bcc3bb), preserved on [archive/pre-audit-2026-12-08](https://github.com/goneyak/rag-llm-obesity/tree/archive/pre-audit-2026-12-08). Baseline tree: `38ac55f6dd927e66dd3667c80073b40c65e7e689`. No open PR at the inventory checkpoint. The tracked source data, guideline text, notebooks and historical report remain unchanged. The report's metrics were deliberately not used to infer defects or set targets. The existing notebook cells are the source inspected in O01.

## Execution and artifact inventory

| Stage | Baseline input | Baseline outputs / downstream usage |
| --- | --- | --- |
| 1 — preprocessing (19 cells) | data/obesity.csv | encoders.pkl, scaler.pkl, processed_data.csv; feeds stages 2 and 3 |
| 2 — clustering (14 cells) | processed_data.csv, raw obesity.csv (positional alignment) | cluster_model.pkl, cluster_summaries.json, obesity_with_clusters.csv; summaries feed stage 4 |
| 3 — prediction (16 cells) | processed_data.csv | prediction_model.pkl, displayed holdout/CV metrics, example inference; helper reloads shared encoders/scaler |
| 4 — RAG/LLM (18 cells) | guideline text/PDF, cluster_summaries.json, API key, embedding/tokenization dependencies | rag_chunks.npz, generated text and BERTScore in memory; no durable recommendation results |

Stages 2 and 3 are sibling paths, not a prediction-to-RAG chain. Stage 4 does not load the classifier or its predictions. There are no executed outputs saved in these four tracked notebooks (execution counts null; code outputs empty). The artifacts directory contains only .gitkeep. No tracked tests or GitHub Actions workflow exist at this baseline. No metric, row count, data distribution, current model availability, clinical source authority, or notebook execution was verified by O01.

Data and source identities (Git blob SHA, not SHA-256 content hashes):

| File | Git blob |
| --- | --- |
| data/obesity.csv | faead200ffa331fb9afca744348d5e8794389dca |
| data/guidelines/obesity_management_guidelines.txt | 9d0a1ad5676446535540dcbd63f934837cceba29 |
| doc/project_report.pdf | 4c1327bfd661f83c605bc7d125471ab16f3806b7 |
| code/1_preprocessing.ipynb | e786d0300847520f94c9398375601760a6c3cf7b |
| code/2_clustering.ipynb | 554e7fda80dd9011cc78d15ad980839dcbe65e01 |
| code/3_prediction.ipynb | d236b8c1f7291222c509a5823f371c9c9675b865 |
| code/4_rag_llm.ipynb | 5657d72dc7fbcd5c9903024496105bbf4477f174 |

## Confirmed static findings and acceptance criteria

Cell numbers are one-based, including markdown. "Confirmed" means observed in source, not a measured runtime impact. "Review" means methodology or clinical evidence must be assessed; it is not an approved redesign.

| ID | Evidence | Finding | Next stage / acceptance |
| --- | --- | --- | --- |
| O01-01 | scripts/create_notebooks.py, scripts/write_readme.py | Hardcoded user-machine paths; direct overwrite; notebook generator runs at import, random IDs; duplicated notebook/README content can restore old defects | O10: controlled generation or retire as historical, no silent overwrite |
| O02-01 | NB1 cells 3, 13, 19 | No explicit schema, duplicate/missingness, range or unknown-category validation before encoding/export | O02: independent source audit; stable row identities; record treatment decisions; preserve raw data |
| O03-01 | NB1 cell 15; NB3 cells 5, 7 | StandardScaler fits all rows before holdout split; CV receives already globally scaled rows | O03: fit transformations only inside training fold; isolate holdout; compare independently recomputed results |
| O03-02 | NB1 cell 13 | MTRANS nominal modes encoded as an arbitrary ordered integer; Euclidean geometry and LR impose spacing assumptions | O03/O04: measure consequences; changing encoding geometry for clustering or changing substantive feature design requires review |
| O04-01 | NB2 cells 5, 7 | Full-cohort KMedoids uses default distance; only k=4..10 tested; in-sample sampled silhouette; refit with different max_iter | O04: reproduce existing configuration, convergence/label-count checks, stability/metric caveats; propose substantive alternatives separately |
| O04-02 | NB2 cells 11, 13 | Raw rows joined to cluster labels by position; length equality cannot prove alignment | O04: bind source IDs/hash and check exact alignment; test reordered inputs |
| O05-01 | NB3 cells 3, 5 | Cross-sectional binary label membership, not a longitudinal outcome; unknown labels silently treated as non-obese | O05: strict label validation, keep binary definition; use accurate classification terminology |
| O05-02 | NB3 cell 16 | Class-weighted predicted probability assigned arbitrary 0.30/0.60 clinical risk labels; independent scaler/model artifacts lack identity binding | O05/O06: avoid clinical risk interpretation; bind preprocessing/model; validation and score reporting |
| O06-01 | NB3 cells 7–12; README dataset note | Evaluation limited to internal split/CV; possible duplicate or synthetic-record correlation, source mix not independently verified | O06: independent recomputation, baseline, metrics and uncertainty; distinguish internal classification from external clinical validity |
| O07-01 | data/guidelines/obesity_management_guidelines.txt | Attribution only says adapted from WHO/CDC/AHA; no precise document versions, per-claim links, or primary source mapping | O07: inventory and label as secondary educational text; verify provenance where possible without expanding corpus; no clinical approval |
| O07-02 | NB4 cells 5, 7, 11 | Sentence filtering drops <=20-char segments, overlapping fixed windows may separate qualifiers, no exact source locations; unsorted glob, unchecked empty chunks, unpinned embedding revision | O07: test text retention, deterministic indexing, source IDs/hash, validation and retrieval behavior; no automatic model replacement |
| O07-03 | NB4 cell 11 | np.load allow_pickle=True despite string/numeric arrays; retrieval lacks validated top_k and shape/finite checks | O07/O10: safe array loading and explicit artifact checks |
| O08-01 | NB4 cells 3, 13, 14, 16 | API key required before local retrieval; Run All automatically sends prompts; first cluster generated twice; no explicit approval guard | O08: separate offline path from provider execution, fail closed; mock only in this audit; no paid/external model call |
| O08-02 | NB4 cells 13, 16 | Prompt impersonates clinician, no explicit abstention/citation verification; cluster aggregates called patient profile; batch results drop retrieved evidence | O08: research-only framing, provenance, error handling and audit trail; model remains Gemini 1.5 Flash unless owner approves change |
| O09-01 | NB4 cell 18 | BERTScore against a retrieved passage selected by the same retriever, not independent expert reference; positional alignment; semantic similarity not factuality or clinical safety | O09: retain BERTScore as descriptive similarity, check alignment and test implementation; new evaluation design needs owner review |
| O10-01 | requirements.txt, NB4 cells 2–3 | Broad lower bounds, inline pip installation and network downloads; potential NumPy/sklearn-extra ABI mismatch; no notebook runner/test dependency contract | O10: verify compatible environment, explicit local/network boundaries, tests; actual incompatibility not yet reproduced |
| O10-02 | NB1–4 paths and artifacts | Relative CWD assumptions; overwrite-prone shared output paths; trusted pickle loads and stale artifact risk | O10: explicit isolated runs, validation, provenance; trusted local pickle only or safe alternative |
| O11-01 | repository inventory | No automated full-flow verification or saved runs | O11: local deterministic fixture/actual-data checks; mocked model, no live inference |
| O12-01 | README and NB3/NB4 | README describes 17 features (dataset header audit pending), risk prediction and recommendation quality beyond demonstrated evidence | O12: correct descriptions, exact observed metrics and limitations; link tested runs |

## Boundary reminders

- Existing LogisticRegression, KMedoids, MiniLM, Gemini and BERTScore are the initial reference configuration, not a commitment to availability or performance.
- All actual model/provider inference that would incur cost is excluded. Do not run Notebook 4 end-to-end at baseline. It contains automatic API calls. No credentials required for O01.
- Static findings are not results; no scientific or clinical quality claim is made.
- O02 starts with source-data integrity verification, not editing models. No dataset or notebook was changed in O01.
