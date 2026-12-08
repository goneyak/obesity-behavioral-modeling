# O12 — V1.1 final audit and residual risks

## Acceptance evidence

Original archive: [a6d684f0](https://github.com/goneyak/rag-llm-obesity/tree/archive/pre-audit-2026-12-08), verified at O12 to still point to a6d684f0d4a2ee25ed4c753d9322275c68bcc3bb. Audited implementation: a3c0e61b4c8ade061cf4f8cc4a30f0ed61c7d3b4 (O11 merge). O12 changes documentation and adds a documentation consistency check; no research algorithm or source modification.

The two original data blobs and original report PDF are byte-identical to the archive (Git blob comparison):
- data/obesity.csv: faead200ffa331fb9afca744348d5e8794389dca
- data/guidelines/obesity_management_guidelines.txt: 9d0a1ad5676446535540dcbd63f934837cceba29
- doc/project_report.pdf: 4c1327bfd661f83c605bc7d125471ab16f3806b7

All original files remain accessible in the archive. The original report is not rewritten or treated as independently reproduced. The audited CSV SHA-256 is b2fbeeba9ad5da5c2a53f8c7fff2cfaa23c76d9d96912085f1b82ca9738756df.

| Stage | Record | PR |
| --- | --- | --- |
| O01 | [Baseline inventory](o01-baseline-audit.md) | [#1](https://github.com/goneyak/rag-llm-obesity/pull/1) |
| O02 | [Data integrity](o02-data-integrity.md) | [#2](https://github.com/goneyak/rag-llm-obesity/pull/2) |
| O03 | [Preprocessing](o03-preprocessing.md) | [#3](https://github.com/goneyak/rag-llm-obesity/pull/3) |
| O04 | [Clustering](o04-clustering.md) | [#5](https://github.com/goneyak/rag-llm-obesity/pull/5) |
| O05 | [Prediction](o05-prediction.md) | [#6](https://github.com/goneyak/rag-llm-obesity/pull/6) |
| O06 | [ML evaluation](o06-ml-evaluation.md) | [#7](https://github.com/goneyak/rag-llm-obesity/pull/7) |
| O07 | [Retrieval](o07-rag-retrieval.md) | [#8](https://github.com/goneyak/rag-llm-obesity/pull/8) |
| O08 | [Generation](o08-generation.md) | [#9](https://github.com/goneyak/rag-llm-obesity/pull/9) |
| O09 | [LLM evaluation](o09-llm-evaluation.md) | [#10](https://github.com/goneyak/rag-llm-obesity/pull/10) |
| O10 | [Engineering](o10-engineering.md) | [#11](https://github.com/goneyak/rag-llm-obesity/pull/11) |
| O11 | [Integration](o11-integration.md) | [#12](https://github.com/goneyak/rag-llm-obesity/pull/12) |

O11 [engineering run 48075042561](https://github.com/goneyak/rag-llm-obesity/actions/runs/48075042561) succeeded: pip check, compileall, 43 unit tests, real-data integrated CLI and all four canonical notebook executions in fixture mode. [Retrieval CI](https://github.com/goneyak/rag-llm-obesity/actions/runs/48075042593) also passed. The source report and compact integration output are downloadable in the CI artifacts subject to retention. This document preserves the key observed numbers independently of artifact expiry.

## Independent ML results

O06 [run 48071373314](https://github.com/goneyak/rag-llm-obesity/actions/runs/48071373314), Python 3.12.16, NumPy 1.26.4, pandas 2.2.3, sklearn 1.5.2. O11 Python 3.11 reproduced the E03 numbers.

| Metric | E01 legacy | E02 local scaling | E03 group-isolated | E04 majority |
| --- | ---: | ---: | ---: | ---: |
| Test n | 423 | 423 | 411 | 411 |
| Accuracy | .730496 | .730496 | .793187 | .537713 |
| Balanced accuracy | .739238 | .739238 | .802155 | .500000 |
| Precision | .661355 | .661355 | .714286 | .000000 |
| Recall | .851282 | .851282 | .921053 | .000000 |
| F1 | .744395 | .744395 | .804598 | .000000 |
| ROC-AUC | .829937 | .830094 | .879709 | .500000 |
| Average precision | .765855 | .765729 | .837266 | .462287 |
| CV mean AUC | .845581 | .845659 | .837207 | .500000 |
| CV SD AUC | .024526 | .024527 | .014864 | .000000 |
| Exact shared train/test groups | 7 | 7 | 0 | 0 |

E01/E02 confusion matrix [[143,85],[29,166]], E03 [[151,70],[15,175]], E04 [[221,0],[190,0]], ordered actual/predicted labels 0,1. E01 random split shares seven exact groups (20 train rows, seven test rows), and fold group counts [3,3,2,1,6]; E03 zero across all five folds. E01/E02 identical split; accuracy unchanged, ROC-AUC +0.0001574449; maximum absolute score change .0034326352. Only 93 test rows shared between E02 and E03. Cannot isolate duplicate-leakage effects from changed split membership. CV SD not a confidence interval. No external test, prospective inference or calibration.

O06 report SHA-256: cca6d993cd5efee340210bafa78bc6b3a7f4affc9304f8f4bd4675a2f191557c. O11 ML report SHA-256: b3aa042fadbe0145515299e414806b260260cd7d2b50305347be698155a71d29.

## Clustering and offline retrieval

O11 selected eight clusters, sampled silhouette .1440254343 and full-cohort .1404276783. These are weakly separated exploratory clusters, not validated clinical phenotypes. Actual count/minor pairs:

| Cluster | Rows | Minors |
| --- | ---: | ---: |
| 0 | 354 | 0 |
| 1 | 255 | 10 |
| 2 | 280 | 22 |
| 3 | 300 | 18 |
| 4 | 166 | 23 |
| 5 | 251 | 19 |
| 6 | 252 | 2 |
| 7 | 253 | 19 |
| Total | 2111 | 113 |

Clustering report SHA-256: 530d8ce69a1a573d1e0d61496f122340134fe1f9a4347fe52536021e8ff9c380. Structural tokenizer fixture produces 98 passages; eight actual aggregate queries, seven abstentions due to mixed ages and one mock output. Separate synthetic probe exercises mock success. No real semantic embeddings, LLM text, BERTScore or clinical recommendation tested. Eligible actual generation count zero, metric null, not zero performance.

## Residual risk and boundaries

| Area | Unresolved / intentionally excluded |
| --- | --- |
| Data | Synthetic-parent/near-duplicate dependence, source licensing/metadata verification, generalizability, rare categories, mixed ages; source unchanged |
| Clustering | Weak silhouette, nominal category encoding, alternative metric/encoding, resampling stability |
| Classification | Cross-sectional labels, nonpaired holdout comparison, calibration and external validation |
| Evidence | Secondary text lacks verifiable primary source citations/versions; no clinical corpus upgrade |
| Retrieval | Local MiniLM checkpoint/revision and optional dependencies not executed; no independent relevance benchmark |
| Generation | Real provider availability and instruction following, factual support and applicability not evaluated |
| Evaluation | BERTScore backend not run; historical top-passage similarity is not independent quality |
| Engineering | Direct pins and Linux CI only; full transitive hash lock, vulnerability scan, adversarial security and other platforms not established |

V1.1 is an engineering and internal ML audit baseline, not clinical validation. V2 proposal [draft PR #4](https://github.com/goneyak/rag-llm-obesity/pull/4) remains separate; owner review is required for research design details, new corpus and model replacement. No paid API calls. Preserve all earlier audit records as historical snapshots; current paths and commands are in the root README.

## Reproduction and closure

Use the current root README commands. The O12 PR requires engineering CI and documentation consistency checks before merge. At that point V1.1 is frozen as the audited baseline, with original archive unchanged; V2 is a separate subsequent research phase.
