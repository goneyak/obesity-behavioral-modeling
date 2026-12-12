# P7 — V2 engineering prototype finalization

Status: engineering prototype implementation complete and merged; independent empirical validation is not complete. The subsequent [engineering CI run 48917375393](https://github.com/goneyak/obesity-behavioral-modeling/actions/runs/48917375393) passed 73 tests and reproduced the structural checks. This milestone does not establish clinical validity, a meaningful semantic retrieval score, or publication-level novelty.

## Version and change boundary

- Original archive: a6d684f0d4a2ee25ed4c753d9322275c68bcc3bb.
- Frozen V1.1 archive: [dbda5aca](https://github.com/goneyak/rag-llm-obesity/tree/archive/v1.1-audited-2026-12-08), verified unchanged at P7.
- P6 merge: 6b6611cca3fc35fba8318dce6db31d608402d9f3.
- Recursive Git blob comparison of P6 against V1.1 found only engineering.yml changed among baseline files. All original data, notebooks, model scripts, dependencies and historical report are unchanged. P7 updates README, CI compile coverage and documentation tests; no algorithm change.
- The research proposal draft [#4](https://github.com/goneyak/rag-llm-obesity/pull/4) is historical; approved design direction is consolidated in [protocol.md](protocol.md).

| Stage | Record | PR |
| --- | --- | --- |
| P1 | [Research protocol](protocol.md) | [#14](https://github.com/goneyak/rag-llm-obesity/pull/14) |
| P2 | [Typed profiles](p02-profile.md) | [#14](https://github.com/goneyak/rag-llm-obesity/pull/14) |
| P3 | [Evidence engineering](p03-evidence.md) | [#15](https://github.com/goneyak/rag-llm-obesity/pull/15) |
| P4 | [Matched retrieval](p04-retrieval.md) | [#16](https://github.com/goneyak/rag-llm-obesity/pull/16) |
| P5 | [Applicability](p05-applicability.md) | [#17](https://github.com/goneyak/rag-llm-obesity/pull/17) |
| P6 | [Evaluation arithmetic/readiness](p06-evaluation.md) | [#18](https://github.com/goneyak/rag-llm-obesity/pull/18) |

## Verified execution evidence

[P6 engineering CI run 48194997474](https://github.com/goneyak/rag-llm-obesity/actions/runs/48194997474), head d76cd17459bca91a5c47b3f867ef28745cb0693f. Logs confirm 70 tests, four notebook executions, actual V1.1 integration, P04/P05/P06 CLI execution. P7 added three documentation/preservation tests; the subsequent main CI linked above confirms 73 passing tests.

- 10 authored development cases, 98 structural passages, A/C/E ten retrievals each, B five retrieved and five excluded. 35 retrievals total.
- D abstains for all ten cases, blocks 50 passage occurrences; C internal placeholders for ten cases. Nonexclusive profile reason counts: minor 1, unknown age 1, malformed/conflicting 2, unapproved source 10. These are policy mechanics, not safety or coverage measurements.
- Held-out cases evaluated 0; eligible semantic/clinical cases 0. All measured-quality fields null, not zero performance.
- Actual semantic retrieval, real LLM and clinical applicability have not been tested. P6 metric functions operate on artificial arithmetic examples only.

Recorded identifiers from P6 logs:

| Artifact/snapshot | SHA-256 |
| --- | --- |
| Case set | 84e6a47454e2e18c4925520873c07d2e1f6dc093b33897d30ffa3643cc0d49fc |
| Registry | 7fb4a492f437bafffc49a2cda80ba29e80047a5fae4f83098afbbeb45a83469b |
| Corpus | 5c79932980a6d7fd9572614adf108c74c5f83074ed563f56ce7999b2d5b5aa4a |
| Annotations | afc3ada421b5415f0c27d1b316727df044761ee50eeeaf9bbb74684e45ff3421 |
| Fixture vectors | 7a75e999cda2283e791151f2cde1f995a49fbcb7f5e4d4d497bbb3918b3d6dde |
| Legacy model export | 90850e93c750f642a2915807c6980e05febbb5ad0da69beab8a289628e8d0d25 |
| Retrieval report (canonical JSON digest) | 08fe7dcf87d74dbed4cfe529dd49a82a55a32f58ec1d7bd55ad95efa5cf021e6 |
| Applicability report (canonical JSON digest) | f4097a1f3f24e36b67899c83999ad07d3a30dde8fa192405e7e34200a4d11bc3 |

Snapshot/report digests are canonical JSON identities (not necessarily file-byte hashes); vectors and legacy model export use raw-byte hashes. CI artifacts subject to retention.

## Next empirical milestone (not executed)

| Gate | Required evidence |
| --- | --- |
| R1 Corpus | Owner-approved scope, source version and rights; recommendation-level review, explicit population/conditions and coverage gaps |
| R2 Encoder | Trusted local MiniLM revision, dependency compatibility, tokenizer truncation and matched-information check; if revision unavailable, no substitution without review |
| R3 Benchmark | Held-out 30-case plan finalized; families disjoint, independent blinded qrels, reviewer records and adjudication; no development tuning on held-out labels |
| R4 Experiment | Real-semantic matched retrieval implementation and execution, source-specific applicability rules and independently reviewed output; appropriate coverage and failure denominators |
| R5 Research report | Paired metrics, uncertainty and sensitivity, exclusions, residual risk and reproducibility. No treatment outcome or patient-care claim |

R1–R5 are a proposed validation sequence, not additional completed engineering. No new source or model authorized by this document. Do not describe V2 as a validated personalized obesity recommendation system. The related-work review is targeted, not systematic. P7 does not implement a clinical corpus onboarding pipeline, a semantic runner, or independent labeling workflow. The present artifact is useful as a reproducible research engineering portfolio prototype, not yet a completed new empirical study.

## Reproduce

Use the [root README](../../README.md) commands. Existing baseline remains reproducible; V2 runs fail closed on current unapproved source. CI verifies code, documentation links and baseline preservation. The prototype is preserved at the completed engineering milestone; no additional empirical study is included in the current review.
