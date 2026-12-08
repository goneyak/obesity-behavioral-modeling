# Obesity Behavioral Modeling & Evidence Retrieval

**V1.1 — audited research baseline.** A reproducible study of cross-sectional obesity-label classification, descriptive behavioral clustering, and an experimental evidence-retrieval/generation contract. This is a research portfolio project, not a clinical decision system.

The original research is preserved in [the pre-audit archive](https://github.com/goneyak/rag-llm-obesity/tree/archive/pre-audit-2026-12-08), including the [original report](doc/project_report.pdf). V1.1 corrects evaluation leakage, identity alignment and engineering defects without replacing the original models or changing the research target. A proposed V2 extension is separate from this validated baseline.

## Research questions and architecture

1. How well can 14 recorded predictors distinguish recorded obese from non-obese labels within the existing dataset?
2. What exploratory groups emerge from the historical KMedoids procedure?
3. Can an evidence retrieval and mock output pipeline preserve source provenance and evaluation eligibility?

```mermaid
flowchart TD
    A[Validated source CSV] --> B[Fixed 14-feature encoding]
    B --> C[Descriptive cohort scaling]
    B --> D[Group-isolated train and CV scaling]
    C --> E[KMedoids]
    D --> F[Logistic regression]
    F --> G[Internal ML evaluation]
    E --> H[Source-bound cluster summaries]
    I[Unverified educational text] --> J[Passages and traceable index]
    J --> K[Cosine retrieval]
    H --> K
    K --> L[Mock-only generation and abstention]
    L --> M[Evaluation eligibility audit]
```

The prediction and clustering/RAG paths are separate; the classifier is not used to generate treatment recommendations.

## Verified results

Source: [O11 integration CI](https://github.com/goneyak/rag-llm-obesity/actions/runs/48075042561) at commit `1f1d82431885be14c2500d6ed4f72dbec0c64e1e`; [O06 comparison CI](https://github.com/goneyak/rag-llm-obesity/actions/runs/48071373314). Full details: [final audit and evidence](docs/o12-final-audit.md).

| Internal evaluation | Legacy E01 | Corrected E03 |
| --- | ---: | ---: |
| Holdout rows | 423 | 411 |
| Accuracy | 0.7305 | 0.7932 |
| Balanced accuracy | 0.7392 | 0.8022 |
| F1 | 0.7444 | 0.8046 |
| ROC-AUC | 0.8299 | 0.8797 |
| Five-fold CV mean ROC-AUC | 0.8456 | 0.8372 |
| Shared exact predictor groups (train/test) | 7 | 0 |

Different test membership means E01/E03 are not a paired performance comparison. E01/E02 use identical partitions and differ only in scaling; ROC-AUC changes by +0.000157, with unchanged accuracy. Exact grouping reduces one known leakage mechanism; it does not establish external generalization or synthetic-parent independence.

KMedoids selected k=8 from k=4–10 (sampled silhouette 0.1440; full-cohort 0.1404). Weak separation limits any interpretation as validated behavioral phenotypes. Of eight descriptive clusters, seven contain minors and abstain from mock generation. The actual text yields 98 passages with the structural tokenizer fixture; eight retrieval queries execute using nonsemantic fixture vectors. One cluster yields mock output. No real semantic retrieval, Gemini generation, BERTScore or clinical validity is measured.

## Dataset and evidence boundaries

- [UCI Obesity Dataset](https://archive.ics.uci.edu/dataset/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition): 2,111 rows, 17 columns including target, 14 model inputs after excluding Height/Weight and target. Original labels retained; ages 14–61. The original description reports about 77% synthetic records; individual synthetic origins are not recoverable from the CSV.
- [Historical guideline text](data/guidelines/obesity_management_guidelines.txt) is an unverified secondary educational adaptation, not authenticated primary guidelines. No source upgrades were performed.
- The binary target is a recorded cross-sectional class, not future risk, diagnosis, calibrated probability or causal effect. Nominal transport coding and mixed feature geometry remain methodological limitations.

## Run the audited baseline

Python 3.11 on Linux is the tested core environment. Use a new output directory/run ID for every execution.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -p 'test_*.py'
python -m scripts.integration --output-dir artifacts/runs/integration-01
python -m scripts.notebook_smoke --run-id notebooks-01
```

The offline integration and notebook smoke use real ML with nonsemantic hash-vector retrieval fixtures, no credentials and no model downloads. They do not evaluate semantic relevance or LLM quality. For a separate local semantic experiment, see [O07](docs/o07-rag-retrieval.md) and [O11](docs/o11-integration.md): optional [dependencies](requirements-semantic.txt) are not CI-validated, and require trusted locally cached English Punkt resources and an explicit cached MiniLM revision. The default notebook semantic path is not tested. Historical Gemini 1.5 Flash and distilbert-base-uncased BERTScore choices remain documented, but live generation and scoring are not enabled.

## Repository map

| Path | Purpose |
| --- | --- |
| [code/](code/) | Four canonical notebooks: EDA, clustering, classification, retrieval/mock evaluation |
| [scripts/](scripts/) | Validated source contracts, ML, retrieval, mock generation, evaluation and integration |
| [tests/](tests/) | Regression tests |
| [docs/](docs/) | Audit scope, evidence, findings and limitations |
| [data/](data/) | Unchanged source CSV and historical text |
| [artifacts/](artifacts/) | Local gitignored run outputs |
| [.github/workflows/](.github/workflows/) | Scoped and integrated CI |

## Audit and extension

See the [audit scope](docs/audit-scope.md), [final audit](docs/o12-final-audit.md), and [original baseline](docs/o01-baseline-audit.md). All O01–O11 engineering stages passed relevant checks; O12 records the audited baseline. Independent retrieval relevance, claim support, applicability, real generation, and external validation remain future work. V2 is a proposed research extension, not an implemented or validated feature of V1.1.

No medical advice, provider credentials, or paid API execution. Do not use for individual care.
