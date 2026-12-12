# Technical documentation

This index separates the 2025 submitted study, the later audited ML and retrieval implementation, and the V2 evidence-retrieval prototype. Start with the [research history and results](research-history.md) for a version-specific account.

## Research history

- [2025 submitted report](../doc/project_report.pdf) and [research history and results](research-history.md)
- [Pre-audit GitHub archive](https://github.com/goneyak/obesity-behavioral-modeling/tree/archive/pre-audit-2026-12-08)
- [V1.1 audited archive](https://github.com/goneyak/obesity-behavioral-modeling/tree/archive/v1.1-audited-2026-12-08)
- [Audit scope](audit-scope.md) and [complete V1.1 audit index and results](o12-final-audit.md)
- [V2 finalization record](v2/p07-finalization.md) and [experiment protocol](v2/protocol.md)

## Dataset and terminology

- [Dataset definitions and terminology](dataset-definitions.md) — authoritative variable meanings and classification scope, with the original report preserved.

## V2 research question

Does structured behavioral topic mapping improve evidence retrieval relative to a natural-language representation of the same observed information? Can explicit applicability checks support appropriate abstention without unnecessarily reducing educational coverage? These are proposed paired experiments, not demonstrated effects. See the [protocol](v2/protocol.md) and [targeted related-work review](proposals/v2-02-related-work-and-gap.md).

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
| [Profile and topics](v2/p02-profile.md) | 20 typed fields; observed, unknown, invalid and conflict states; explicit context; matched-information C/E queries |
| [Evidence registry](v2/p03-evidence.md) | Source identity, rights status, authority and separate passage annotations; unapproved source ingestion blocked |
| [Matched retrieval](v2/p04-retrieval.md) | Shared corpus, index and top-k; source-bound V1.1 medoid comparator; ranks and hashes |
| [Applicability](v2/p05-applicability.md) | C/D comparison with identical ranks; explicit source blocking, profile checks and artificial rule probes |
| [Evaluation](v2/p06-evaluation.md) | Graded qrels arithmetic, matched C−E contrasts, split isolation, explicit claim and abstention denominators; readiness gate |

### Observed V2 execution

[Engineering CI run 48917375393](https://github.com/goneyak/obesity-behavioral-modeling/actions/runs/48917375393), commit `ea834fe5e9fc5430a6c782ee750080a830e7277c`: 73 regression tests passed, four V1.1 notebooks executed, ten authored development profiles processed; 98 passages from the existing historical text.

| Arm | Structural retrieval runs | Excluded |
| --- | ---: | ---: |
| A Generic | 10 | 0 |
| B Cluster summary | 5 | 5 |
| C Structured | 10 | 0 |
| E Natural language | 10 | 0 |

D uses the C ranking and abstains on all ten development cases; 50 retrieved passage occurrences are blocked because the source is unapproved. C produces internal nonclinical placeholders only. This is a source policy verification, **not a measured safety rate, clinical applicability or retrieval quality**. The hash-vector fixture is deliberately nonsemantic. All actual semantic and clinical metrics are null; no held-out cases evaluated, no independent qrels, no live LLM calls. Six official source candidates are registered as metadata only. 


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

The last command intentionally reports blocked readiness and null performance metrics. The later pre-audit GitHub MiniLM, Gemini 1.5 Flash and BERTScore model choices are documented; [optional semantic dependencies](../requirements-semantic.txt) have not been verified. The default V1.1 semantic notebook path is not CI-tested. See [O07](o07-rag-retrieval.md) and [O11](o11-integration.md). 


## Research validation still required

1. Authorize a versioned primary corpus with documented rights and reviewed recommendation-level applicability.
2. Verify the cached MiniLM revision and token budget; ensure C/E facts are not lost through truncation.
3. Freeze independent held-out case families, obtain blinded relevance and claim judgments, adjudicate and lock the labels.
4. Implement the approved real-semantic evaluation path; run paired comparisons, applicability and coverage analysis with transparent exclusions and uncertainty.

See the [audit scope](audit-scope.md) and [P7 finalization record](v2/p07-finalization.md). No actual medical recommendation, diagnosis, real LLM or paid API execution. Do not use for individual care. Source licensing, independent review and research validation remain open.
