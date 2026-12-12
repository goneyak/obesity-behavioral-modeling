# Obesity Behavioral Modeling

**Leakage-aware machine learning and exploratory clustering**

An individual Georgia Tech ISyE 6740 project examining whether lifestyle, demographic and behavioral features can classify recorded obesity status, and how reliably that performance can be evaluated. The original coursework was revisited to audit data leakage, strengthen validation and make the experiments reproducible.

## Key results

| ROC-AUC | Balanced accuracy | Exact predictor-group overlap |
| ---: | ---: | ---: |
| **0.8797** | **0.8022** | **7 → 0** |

Results from the audited V1.1 group-isolated holdout (411 records). Overlap refers to exact groups shared between training and test sets in the original versus corrected split. These are internal evaluation results, not clinical validation.

## Research design

The study combines two complementary analyses:

- **Classification:** logistic regression on 14 predictors, excluding height and weight to avoid directly encoding the measurements used to construct obesity labels.
- **Clustering:** K-Medoids to explore patterns in the cohort without using obesity labels as clustering features.

The audit retains the pre-audit GitHub models and binary target definition. Its main contribution is a more defensible evaluation protocol; the [2025 submitted report](doc/project_report.pdf) describes an earlier clinical and behavioral design.

```mermaid
flowchart LR
    A[UCI obesity data] --> B[Data integrity audit]
    B --> C[Exploratory K-Medoids]
    B --> D[14-feature classification]
    D --> E[Exact predictor group isolation]
    E --> F[Training-only preprocessing]
    F --> G[Held-out and cross-validation metrics]
    C --> H[Cluster interpretation]
```

## Data

The [UCI Obesity Dataset](https://doi.org/10.24432/C5H31Z) contains 2,111 records, 16 input attributes and a recorded obesity-level label, with ages spanning 14–61 in Mexico, Peru and Colombia. Approximately 77% of records were generated synthetically according to the source documentation; individual synthetic provenance is unavailable.

The repository preserves the original [CSV](data/obesity.csv). The classifier uses 14 predictors and combines the three obesity categories into a binary target; it classifies recorded status. SCC denotes calorie consumption monitoring; MTRANS is a nominal transport category. See [dataset definitions](docs/dataset-definitions.md) for the feature dictionary and historical terminology correction.

**Attribution:** Fabio Mendoza Palechor and Alexis De la Hoz Manotas (2019), *Estimation of Obesity Levels Based On Eating Habits and Physical Condition*, UCI Machine Learning Repository, [DOI: 10.24432/C5H31Z](https://doi.org/10.24432/C5H31Z). Dataset license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The tracked CSV is unchanged from the original coursework archive; feature transformations occur during analysis. This license does not extend to the repository's separate historical guideline text or code. See the [source data paper](https://doi.org/10.1016/j.dib.2019.104344).

## Evaluation and leakage audit

The original workflow scaled data before splitting and allowed identical predictor groups to appear on both sides of the train/test boundary. The revised evaluation fits preprocessing within training folds and isolates exact predictor groups in the holdout and all five CV folds.

| Metric | Original split (E01) | Fold-local scaling (E02) | Group-isolated (E03) | Majority baseline (E04) |
| --- | ---: | ---: | ---: | ---: |
| Test records | 423 | 423 | 411 | 411 |
| Accuracy | 0.7305 | 0.7305 | 0.7932 | 0.5377 |
| Balanced accuracy | 0.7392 | 0.7392 | 0.8022 | 0.5000 |
| F1 (obesity class) | 0.7444 | 0.7444 | 0.8046 | 0.0000 |
| ROC-AUC | 0.8299 | 0.8301 | 0.8797 | 0.5000 |
| Five-fold mean ROC-AUC | 0.8456 | 0.8457 | 0.8372 | 0.5000 |
| Shared exact predictor groups | 7 | 7 | 0 | 0 |

E01 is a historical, leakage-prone reference, not a valid performance estimate. E01 and E02 use the same split; fold-local scaling changes ROC-AUC by only +0.000157. E03 uses a different holdout, so its higher holdout score cannot be attributed solely to leakage correction. Group isolation does not address unknown synthetic-parent relationships or near-duplicates.

Evidence: [complete audit and results](docs/o12-final-audit.md), [evaluation design](docs/o06-ml-evaluation.md), [ML evaluation CI](https://github.com/goneyak/rag-llm-obesity/actions/runs/48071373314), [independent engineering rerun](https://github.com/goneyak/rag-llm-obesity/actions/runs/48075042561).

A separate [paired sensitivity experiment](docs/transport-encoding.md) compares ordinal and one-hot transport encoding using the same V1.1 holdout and CV folds. The default model remains unchanged.

## Exploratory clustering

K-Medoids selected eight clusters. The full-cohort silhouette score was **0.1404**, indicating weak separation. The clusters are useful for exploratory description, but are not validated clinical phenotypes or treatment groups. See the [clustering analysis](docs/o04-clustering.md).

## Reproduce the experiments

Python 3.11 on Linux; install dependencies from the repository root. Use fresh output paths.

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

The integrated workflow includes offline retrieval fixtures, not live LLM calls. [Engineering CI](https://github.com/goneyak/rag-llm-obesity/actions/runs/48194997474) previously passed 70 regression tests and executed all four notebooks in the offline engineering path.

| Path | Contents |
| --- | --- |
| [code/](code/) | Four audited notebooks |
| [scripts/](scripts/) | Data audit, preprocessing, clustering, ML evaluation and integration |
| [tests/](tests/) | Regression and documentation tests |
| [docs/](docs/README.md) | Technical documentation, experiment history and reproduction details |
| [Original report](doc/project_report.pdf) | Preserved academic submission |

## Limitations

This is a cross-sectional dataset with a high proportion of synthetic records, weak cluster separation and no external validation or calibration. Exact duplicate isolation is not sufficient to rule out synthetic-parent dependence. The results describe recorded label classification, not causality, diagnosis, prospective prediction or intervention effectiveness.

## Future research: evidence retrieval

A separate V2 prototype explores behavior-conditioned evidence retrieval, source provenance and applicability-based abstention. It implements matched retrieval experiments and evaluation contracts using a deliberately nonsemantic hash-vector fixture. No independent semantic relevance judgments, held-out clinical evaluation, live LLM output or clinical performance metrics are available.

See the [source registry](v2/evidence/source_registry.json) and [V2 engineering record](docs/v2/p07-finalization.md) for status and open validation requirements.

## Academic context

Individual coursework, Georgia Institute of Technology — ISyE 6740 (Computational Data Analysis). The [original report](doc/project_report.pdf) and [original archive](https://github.com/goneyak/rag-llm-obesity/tree/archive/pre-audit-2026-12-08) are preserved unchanged; the [audited V1.1 archive](https://github.com/goneyak/rag-llm-obesity/tree/archive/v1.1-audited-2026-12-08) records the subsequent methodological and engineering work. This repository is for research and education, not individual clinical care.
