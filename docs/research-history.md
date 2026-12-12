# Research history and results

This record distinguishes the 2025 academic submission from the later GitHub implementation and subsequent engineering work. Results are attributed to the version in which they were obtained.

## 2025 submitted study

Source: [original report](../doc/project_report.pdf), sections 1–4 and Appendices A–B.

### Methods

The project investigated precision-oriented obesity information generation using clinical and lifestyle features. It calculated BMI from weight and height, explored associations and used Random Forest Gini importance to inform feature selection. BMI accounted for approximately 42% of reported feature importance; this is not evidence of causal effects because BMI is closely connected to the target definition.

The report describes K-Medoids using 13 features, K=2–20, 10 selected clusters and silhouette 0.1086. It also describes a separate binary Logistic Regression classifier with an 80/20 stratified split. The report discusses BMI and weight among influential classification features. No numerical classifier accuracy is stated here because it was not established from the reviewed report text. The later 14-predictor ML metrics below belong to a different implementation.

The original RAG pipeline used three clinical guidelines, two-sentence chunks (6,551 reported), Sentence-BERT, cosine similarity and Gemini 1.5 Pro. Representative cluster summaries and sampled individual profiles were used to generate responses. The classifier was a complementary analysis rather than the input to the reported RAG comparison.

### Reported cluster characteristics

| Cluster | Records | Mean BMI |
| --- | ---: | ---: |
| 0 | 259 | 26.6 |
| 1 | 241 | 34.6 |
| 2 | 200 | 28.1 |
| 3 | 177 | 25.2 |
| 4 | 319 | 23.6 |
| 5 | 139 | 23.0 |
| 6 | 119 | 29.3 |
| 7 | 198 | 24.4 |
| 8 | 130 | 34.8 |
| 9 | 329 | 42.1 |

Source: Appendix B. For example, clusters 5 and 7 had similar mean BMI but different reported activity patterns. Low silhouette indicates weak separation, so these are exploratory groups rather than validated phenotypes.

### Reported response similarity

The study selected three clusters (1, 4 and 9) and sampled five records from each. Each individual response was compared with its cluster's representative response using BERTScore F1.

| Cluster | Comparisons | Mean F1 |
| --- | ---: | ---: |
| 1 | 5 | 0.8723 |
| 4 | 5 | 0.8691 |
| 9 | 5 | 0.8724 |
| Mean | 15 | 0.8713 |

The overall value is calculated from the three equally sized groups' reported means (rounded). Individual scores ranged 0.8591–0.8984. A separate inter-cluster comparison reported mean F1 0.8204. These are semantic similarity findings, not accuracy, factual support, clinical equivalence or intervention outcomes.

The original PDF is preserved. See [dataset definitions](dataset-definitions.md) for the SCC terminology correction and the distinction between cross-sectional classification and future risk.

## Later GitHub implementation and V1.1

| Component | 2025 report | Pre-audit GitHub implementation | Audited V1.1 |
| --- | --- | --- | --- |
| Classification | Binary Logistic Regression with BMI-related inputs described | 14 predictors excluding height/weight/BMI | Same predictors and model, corrected split/scaling |
| Clustering | 13 features, BMI included, K=2–20 | 14 predictors, K=4–10 | Same feature geometry, convergence and identity checks |
| Retrieval corpus | 3 guidelines | Secondary educational text | Same text, source-bound chunking |
| Chunking | 2 sentences | 3 sentences, stride 2 | 3 units, stride 2, headings and short fragments retained |
| Generation | Gemini 1.5 Pro | Gemini 1.5 Flash code | Offline mock generation |
| BERTScore | Individual versus cluster response | Generated response versus top retrieved passage | Evaluation contract and eligibility checks |

The [pre-audit archive](https://github.com/goneyak/obesity-behavioral-modeling/tree/archive/pre-audit-2026-12-08) is a later implementation, not an exact executable snapshot of the submitted study. The [V1.1 archive](https://github.com/goneyak/obesity-behavioral-modeling/tree/archive/v1.1-audited-2026-12-08) preserves the audited implementation.

### V1.1 classification

The [ML audit](o06-ml-evaluation.md) and [final result record](o12-final-audit.md) document E01–E04. The group-isolated E03 holdout contains 411 records, including 190 positive labels. The confusion matrix is TN 151, FP 70, FN 15, TP 175. Accuracy 0.793187, balanced accuracy 0.802155, precision 0.714286, recall 0.921053, F1 0.804598 and ROC-AUC 0.879709. Five-fold mean AUC is 0.837207 (SD 0.014864). This is internal classification of recorded labels. E01/E02 share a test split, whereas E03 changes test membership. No causal performance attribution follows from comparing E02 and E03.

### V1.1 behavioral clustering

The [clustering CI run](https://github.com/goneyak/obesity-behavioral-modeling/actions/runs/48074654329) logged all seven valid candidates:

| K | Sampled silhouette |
| ---: | ---: |
| 4 | 0.1256 |
| 5 | 0.1249 |
| 6 | 0.1280 |
| 7 | 0.1343 |
| 8 | 0.1440 |
| 9 | 0.1337 |
| 10 | 0.1365 |

The final K=8 refit converged, with full-cohort silhouette 0.1404 and selection/refit ARI 1.0. ARI here compares the selection and final refit, not stability under resampling.

| Cluster | n | Mean age | Mean BMI | FAF score | Recorded obesity % | Minors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 354 | 35.0 | 31.06 | 0.89 | 54.5 | 0 |
| 1 | 255 | 22.7 | 29.37 | 0.92 | 48.6 | 10 |
| 2 | 280 | 21.5 | 27.04 | 0.61 | 33.6 | 22 |
| 3 | 300 | 20.5 | 32.66 | 1.58 | 52.7 | 18 |
| 4 | 166 | 20.4 | 23.77 | 2.26 | 19.3 | 23 |
| 5 | 251 | 21.9 | 26.40 | 0.46 | 26.3 | 19 |
| 6 | 252 | 24.9 | 36.51 | 0.13 | 79.0 | 2 |
| 7 | 253 | 23.1 | 27.94 | 1.65 | 41.9 | 19 |

Rounded from the logged cluster summaries; obesity percentage sums the three recorded obesity classes divided by cluster size. BMI is calculated after clustering and FAF is an encoded score, not a clinical time unit. The results do not establish cause or treatment eligibility. Mixed-age generation is withheld for seven clusters; the adult-only aggregate is exercised with mock output.

### V1.1 retrieval and generation

Current retrieval preserves exact text spans and source identities, with deterministic cosine ranking. The offline integration uses 98 structural passages from a single secondary text, untrained Punkt and a hash-vector fixture; 98 is not a compressed version of the original 6,551-chunk corpus. The optional local MiniLM path is distinct from the tested structural path. The active generation notebook is mock-only; the historical top-passage BERTScore contract differs from the original study's response-to-response comparison.

See [retrieval audit](o07-rag-retrieval.md), [generation contract](o08-generation.md) and [evaluation contract](o09-llm-evaluation.md).

## V2 extension

The [protocol](v2/protocol.md) extends the personalization question with structured behavioral topics versus natural-language representations of matched observed information. The implementation provides source checks, matched retrieval and evaluation arithmetic on development fixtures. It does not establish semantic retrieval improvement or clinical applicability. The [finalization record](v2/p07-finalization.md) and [technical index](README.md) document the implementation and verification.

No new empirical study, model replacement or corpus acquisition is part of this documentation review.
