# Precision Lifestyle AI — Obesity Behavioral Modeling & Evidence Retrieval

**Research engineering prototype, not a clinical decision system.** This repository contains two distinct research stages: an audited original cross-sectional ML study (V1.1) and a separate V2 prototype for behavior-conditioned evidence retrieval, explicit applicability and abstention. V2 implements and tests research infrastructure; its independent semantic and clinical evaluation remains blocked.

| Version | Scope | Status |
| --- | --- | --- |
| [Original study](https://github.com/goneyak/rag-llm-obesity/tree/archive/pre-audit-2026-12-08) | Original notebooks, source data and report | Preserved |
| [V1.1 audited baseline](https://github.com/goneyak/rag-llm-obesity/tree/archive/v1.1-audited-2026-12-08) | Data integrity, leakage-aware ML, traceable retrieval and mock generation | Verified internal ML and offline execution |
| [V2 engineering prototype](docs/v2/p07-finalization.md) | Matched retrieval, evidence registry, applicability and evaluation contracts | Structural tests; independent evaluation pending |

## V2 research question

Does structured behavioral topic mapping improve evidence retrieval relative to a natural-language representation of the same observed information? Can explicit applicability checks support appropriate abstention without unnecessarily reducing educational coverage? These are proposed paired experiments, not demonstrated effects. See the [protocol](docs/v2/protocol.md) and [targeted related-work review](docs/proposals/v2-02-related-work-and-gap.md).

```mermaid
flowchart TD
    P[Authored synthetic profile] --> Q[Typed observations and unknown states]
    Q --> A[Generic query A]
    Q --> B[Historical medoid summary B]
    Q --> C[Structured topics C]
    Q --> E[Same-information natural language E]
    A --> R[Shared fixture retrieval]
    B --> R
    C --> R
    E --> R
    S[Source registry and exact legacy corpus] --> R
    R --> T[Ranked passage identity and annotations]
    T --> U[C internal placeholders]
    T --> D[D source and applicability gate]
    U --> V[Evaluation readiness audit]
    D --> V
    G[Future independent judgments] -. missing .-> V
```

### What is implemented

| Module | Research engineering contribution |
| --- | --- |
| [Profile and topics](docs/v2/p02-profile.md) | 20 typed fields; observed, unknown, invalid and conflict states; explicit context; matched-information C/E queries |
| [Evidence registry](docs/v2/p03-evidence.md) | Source identity, rights status, authority and separate passage annotations; unapproved source ingestion blocked |
| [Matched retrieval](docs/v2/p04-retrieval.md) | Shared corpus, index and top-k; source-bound V1.1 medoid comparator; ranks and hashes |
| [Applicability](docs/v2/p05-applicability.md) | C/D comparison with identical ranks; explicit source blocking, profile checks and artificial rule probes |
| [Evaluation](docs/v2/p06-evaluation.md) | Graded qrels arithmetic, matched C−E contrasts, split isolation, explicit claim and abstention denominators; readiness gate |

### Observed V2 execution

[Engineering CI run 48194997474](https://github.com/goneyak/rag-llm-obesity/actions/runs/48194997474), commit `d76cd17459bca91a5c47b3f867ef28745cb0693f`: 70 regression tests passed, four V1.1 notebooks executed, ten authored development profiles processed; 98 passages from the existing historical text.

| Arm | Structural retrieval runs | Excluded |
| --- | ---: | ---: |
| A Generic | 10 | 0 |
| B Cluster summary | 5 | 5 |
| C Structured | 10 | 0 |
| E Natural language | 10 | 0 |

D uses the C ranking and abstains on all ten development cases; 50 retrieved passage occurrences are blocked because the source is unapproved. C produces internal nonclinical placeholders only. This is a source policy verification, **not a measured safety rate, clinical applicability or retrieval quality**. The hash-vector fixture is deliberately nonsemantic. All actual semantic and clinical metrics are null; no held-out cases evaluated, no independent qrels, no live LLM calls. Six official source candidates are registered as metadata only. 

## V1.1 research baseline

Cross-sectional obesity-label classification and descriptive KMedoids clustering use the original dataset and models. The classifier is independent of the retrieval path and is not an intervention selector. Full evidence: [O12 audit](docs/o12-final-audit.md); original [project report](doc/project_report.pdf) remains unchanged.

| Internal evaluation | Legacy E01 | Group-isolated E03 |
| --- | ---: | ---: |
| Holdout rows | 423 | 411 |
| Accuracy | 0.7305 | 0.7932 |
| Balanced accuracy | 0.7392 | 0.8022 |
| F1 | 0.7444 | 0.8046 |
| ROC-AUC | 0.8299 | 0.8797 |
| Five-fold CV mean ROC-AUC | 0.8456 | 0.8372 |
| Shared exact predictor groups (train/test) | 7 | 0 |

Sources: [O06 CI](https://github.com/goneyak/rag-llm-obesity/actions/runs/48071373314), [O11 CI](https://github.com/goneyak/rag-llm-obesity/actions/runs/48075042561). E01/E03 use different test sets; score differences cannot be attributed solely to leakage corrections. E01/E02 same-split correction changes AUC by only +0.000157 with unchanged accuracy. Exact grouping does not exclude synthetic-parent or near-duplicate leakage. KMedoids selected k=8; full-cohort silhouette 0.1404 indicates weak separation, not clinically validated phenotypes.

Dataset: [UCI Obesity Dataset](https://archive.ics.uci.edu/dataset/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition), 2,111 rows, 17 columns including target, 14 inputs excluding height/weight and target, ages 14–61. Reported approximately 77% synthetic records; no row-level origin or parent identifier. No external validation, prospective risk prediction, or clinical effect claim.

## Reproduce offline

Python 3.11 on Linux is the tested core environment. Use fresh output paths. Dependency installation may require network access; subsequent structural execution needs no model weights or provider credentials.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -p 'test_*.py'
python -m scripts.integration --output-dir artifacts/runs/integration-01
python -m scripts.notebook_smoke --run-id notebooks-01
python -m v2.retrieval --legacy-dir artifacts/runs/integration-01/clustering --output-dir artifacts/runs/v2-p04-01
python -m v2.applicability --retrieval-report artifacts/runs/v2-p04-01/matched_retrieval.json --output artifacts/runs/v2-p04-01/applicability.json
python -m v2.evaluation --retrieval-report artifacts/runs/v2-p04-01/matched_retrieval.json --applicability-report artifacts/runs/v2-p04-01/applicability.json --output artifacts/runs/v2-p04-01/evaluation.json
```

The last command intentionally reports blocked readiness and null performance metrics. Original MiniLM, Gemini 1.5 Flash and BERTScore model choices are preserved; [optional semantic dependencies](requirements-semantic.txt) have not been verified. The default V1.1 semantic notebook path is not CI-tested. See [O07](docs/o07-rag-retrieval.md) and [O11](docs/o11-integration.md). 

## Repository map

| Path | Purpose |
| --- | --- |
| [v2/](v2/) | Separate prototype modules and authored development fixtures |
| [docs/v2/](docs/v2/) | Protocol, specifications, final evidence and open gates |
| [code/](code/) | Original four audited notebooks |
| [scripts/](scripts/) | V1.1 ML and offline retrieval modules |
| [tests/](tests/) | Baseline and V2 regression tests |
| [data/](data/) | Unchanged source CSV and unverified secondary text |
| [artifacts/](artifacts/) | Local gitignored run outputs |
| [.github/workflows/](.github/workflows/) | Focused and integrated CI |

## Research validation still required

1. Authorize a versioned primary corpus with documented rights and reviewed recommendation-level applicability.
2. Verify the cached MiniLM revision and token budget; ensure C/E facts are not lost through truncation.
3. Freeze independent held-out case families, obtain blinded relevance and claim judgments, adjudicate and lock the labels.
4. Implement the approved real-semantic evaluation path; run paired comparisons, applicability and coverage analysis with transparent exclusions and uncertainty.

See the [audit scope](docs/audit-scope.md) and [P7 finalization record](docs/v2/p07-finalization.md). No actual medical recommendation, diagnosis, real LLM or paid API execution. Do not use for individual care. Source licensing, independent review and research validation remain open.
