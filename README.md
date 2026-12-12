# Obesity Behavioral Modeling

**Patient segmentation, guideline-grounded generation, and leakage-aware classification**

Individual Georgia Tech ISyE 6740 (Computational Data Analysis) project exploring how clinical and lifestyle profiles can inform obesity-related evidence retrieval and generated information. The 2025 coursework combined K-Medoids, Logistic Regression and RAG with Gemini. A later engineering audit strengthened internal ML evaluation and reproducibility; a separate V2 prototype extends the evidence-retrieval research question.

[Original research report](doc/project_report.pdf) · [Research history and results](docs/research-history.md) · [Technical documentation](docs/README.md)

## Research highlights

| 2025 submitted study | Audited V1.1 classification | Audited V1.1 clustering |
| --- | --- | --- |
| **0.8713** mean BERTScore F1 | **0.8797** ROC-AUC | **8** behavioral clusters |
| 15 individual-to-cluster response comparisons across 3 clusters | 411-record group-isolated holdout | 0.1404 full-cohort silhouette |

These results belong to different study versions. BERTScore measures response similarity, not clinical correctness; the V1.1 metrics describe internal recorded-label classification and exploratory grouping.

## 1. Original research (2025)

**Research question:** Can representative cluster profiles support guideline-grounded responses that are semantically similar to responses generated from individual profiles?

The submitted study used 2,111 records, BMI feature engineering, Random Forest feature importance and K-Medoids with 13 selected features. It evaluated a separate binary Logistic Regression classifier and a RAG pipeline using three clinical practice guidelines, 6,551 two-sentence chunks, Sentence-BERT, cosine retrieval and Gemini 1.5 Pro.

```mermaid
flowchart TD
    A[Obesity data and BMI] --> B[Random Forest feature importance]
    A --> C[Binary Logistic Regression]
    B --> D[K-Medoids: 10 clusters]
    D --> E[Cluster representative profiles]
    D --> F[Sampled individual profiles]
    G[Three clinical guidelines] --> H[Sentence-BERT and cosine retrieval]
    E --> H
    F --> H
    H --> I[Gemini 1.5 Pro]
    I --> J[Cluster versus individual response similarity]
```

### Reported findings

| Measure | Result |
| --- | ---: |
| Selected K-Medoids clusters | 10 |
| Highest silhouette (K=2–20) | 0.1086 |
| Cluster 1 mean BERTScore F1 | 0.8723 |
| Cluster 4 mean BERTScore F1 | 0.8691 |
| Cluster 9 mean BERTScore F1 | 0.8724 |
| Mean across the 15 comparisons | 0.8713 |
| Separate inter-cluster response comparison, mean F1 | 0.8204 |

The reported individual comparison scores ranged from 0.8591 to 0.8984. Representative profiles produced semantically similar responses, but substantial similarity across different clusters also raised a question about the degree of personalization.

Source: [submitted report, sections 3–4 and Appendix B](doc/project_report.pdf). These are historical reported results, not a rerun of the current notebooks.

## 2. V1.1 — Methodological and engineering audit

The later GitHub implementation shifted to 14 demographic and behavioral predictors, excluding height, weight and BMI from both classifier and clustering inputs. BMI is calculated after clustering for descriptive interpretation. The audit retains that implementation's algorithms and binary target, separates descriptive clustering from predictive preprocessing, and isolates exact predictor groups across evaluation partitions.

### Classification

| Metric | Pre-audit split (E01) | Fold-local scaling (E02) | Group-isolated (E03) | Majority baseline (E04) |
| --- | ---: | ---: | ---: | ---: |
| Test records | 423 | 423 | 411 | 411 |
| Accuracy | 0.7305 | 0.7305 | 0.7932 | 0.5377 |
| Balanced accuracy | 0.7392 | 0.7392 | 0.8022 | 0.5000 |
| F1 (obesity class) | 0.7444 | 0.7444 | 0.8046 | 0.0000 |
| ROC-AUC | 0.8299 | 0.8301 | 0.8797 | 0.5000 |
| Five-fold mean ROC-AUC | 0.8456 | 0.8457 | 0.8372 | 0.5000 |
| Shared exact predictor groups | 7 | 7 | 0 | 0 |

E01 reproduces the later pre-audit GitHub workflow with global scaling; E02 changes scaling on the same split. E03 uses a different holdout, so its higher holdout AUC is not an isolated estimate of the effect of correcting duplicate leakage. The classifier predicts the recorded binary obesity label, not prospective disease risk.

### Clustering and retrieval

K-Medoids selected eight clusters from K=4–10 (sampled silhouette 0.1440; full-cohort silhouette 0.1404). Cluster summaries are used as retrieval queries, separately from classifier predictions. The audited retrieval implementation retains MiniLM and cosine ranking, adds section-aware chunking, source spans, stable passage IDs and integrity checks. Its secondary-text corpus is distinct from the three guidelines in the original report. Current generation and integration checks use offline fixtures; the active notebook does not call Gemini.

See [audited results](docs/o12-final-audit.md), [clustering details](docs/research-history.md#v11-behavioral-clustering), and [retrieval implementation](docs/o07-rag-retrieval.md).

## 3. V2 — Evidence-retrieval research prototype

A separate prototype explores structured behavioral profiles, matched query representations and evidence applicability. It includes a 20-field typed profile, explicit missing/conflicting states, a source registry, four matched retrieval arms and a gate that reuses the structured arm's rankings. The evaluation framework defines nDCG@5, recall, precision, MRR and abstention metrics. Ten authored development cases exercise the pipeline using nonsemantic hash-vector fixtures; real semantic and clinical quality have not been evaluated.

[Protocol](docs/v2/protocol.md) · [Implementation and verification](docs/v2/p07-finalization.md) · [Source registry](v2/evidence/source_registry.json)

## Data

The [UCI Obesity Dataset](https://doi.org/10.24432/C5H31Z) contains 2,111 records, 16 input attributes and a recorded obesity-level label, ages 14–61, from Mexico, Peru and Colombia. Approximately 77% of records were generated synthetically according to the source documentation. The tracked [CSV](data/obesity.csv) is unchanged from the pre-audit GitHub archive. See [dataset definitions](docs/dataset-definitions.md).

Attribution: Fabio Mendoza Palechor and Alexis De la Hoz Manotas (2019), *Estimation of Obesity Levels Based On Eating Habits and Physical Condition*, UCI Machine Learning Repository, DOI 10.24432/C5H31Z, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Source data paper](https://doi.org/10.1016/j.dib.2019.104344). The dataset license does not cover the separate historical guideline text or repository code.

## Reproduce the audited implementation

Python 3.11 on Linux, from the repository root. Use fresh output paths.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -p 'test_*.py'
python -m scripts.ml_evaluation --output /tmp/obesity-ml-evaluation.json
python -m scripts.integration --output-dir artifacts/runs/integration-01
python -m scripts.notebook_smoke --run-id notebooks-01
```

[Verified engineering run](https://github.com/goneyak/obesity-behavioral-modeling/actions/runs/48917375393): 73 tests passed, four audited notebooks executed in offline mode, and V2 structural checks completed. These commands reproduce the later audited implementation, not the 2025 report's live generation experiment. V2 commands are in the [technical index](docs/README.md).

| Path | Contents |
| --- | --- |
| [code/](code/) | Four audited notebooks |
| [scripts/](scripts/) | Data integrity, ML, retrieval and integration |
| [v2/](v2/) | Separate evidence-retrieval research prototype |
| [tests/](tests/) | Regression and documentation tests |
| [docs/](docs/README.md) | Technical records and research history |

## Scope and limitations

The dataset is cross-sectional and predominantly synthetic, and exact predictor-group isolation cannot identify unknown synthetic-parent dependencies. Clusters have weak separation; BERTScore is a similarity metric rather than evidence of clinical accuracy or treatment effectiveness. No external clinical validation or calibrated prospective risk estimation has been established. Research and education only.

The [original report](doc/project_report.pdf), [pre-audit GitHub archive](https://github.com/goneyak/obesity-behavioral-modeling/tree/archive/pre-audit-2026-12-08) and [audited V1.1 archive](https://github.com/goneyak/obesity-behavioral-modeling/tree/archive/v1.1-audited-2026-12-08) are preserved.
