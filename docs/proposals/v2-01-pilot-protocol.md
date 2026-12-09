# V2-01 — Precision Lifestyle AI pilot research protocol

Status: detailed proposal for owner review; not preregistered, not executed. V1.1 is preserved at dbda5aca27b06130ded87c4536e8c15d72626bef (archive/v1.1-audited-2026-12-08). This protocol introduces no code, data, provider or model changes.

## Rationale and bounded contribution

V1.1 observed weak cluster separation (full silhouette 0.1404) and seven of eight mixed-age aggregates. Internal classifier AUC is not a measure of intervention suitability. The UCI dataset description reports 77% synthetic records and 23% survey responses from Mexico, Peru and Colombia; individual origins are absent. NICE NG246 emphasizes needs, preferences and contextual barriers. These establish design motivation, not proof that profile-aware retrieval improves clinical outcomes.

References checked 2026-12-08:
- UCI dataset: https://archive.ics.uci.edu/dataset/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition
- Dataset paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC6710633/
- NICE behavioral interventions: https://www.nice.org.uk/guidance/ng246/chapter/Behavioural-overweight-and-obesity-management-interventions
- NICE discussion and referral: https://www.nice.org.uk/guidance/ng246/chapter/Discussing-results-and-referral

These links are background references, not ingested clinical evidence. A comprehensive competing-work review and novelty assessment remain open; do not claim first-of-kind research.

## Question and estimand

Primary question: on matched authored adult educational cases, does a structured representation of observed behaviors improve relevance-ranked retrieval versus a generic query and the historical cluster-summary query? Secondary: does an explicit applicability gate reduce inappropriate output without eliminating useful educational coverage? No patient intervention, clinical benefit, causal or diagnostic estimand.

## Matched experiment

| Arm | Representation | Retrieval | Output |
| --- | --- | --- | --- |
| A | Fixed generic educational query | Same model/corpus/top-k | Not needed for primary retrieval |
| B | Historical cluster summary assigned by nearest fitted medoid using V1.1 transform | Same | Retrieval-only historical comparator |
| C | Observed individual behavior/topic representation | Same | Deterministic educational output |
| D | C retrieval plus applicability checks | Same ranking as C before gating | Deterministic educational output or abstention |

A–C use the same complete adult synthetic cases, not independently sampled groups. B is defined only when all 14 required encoded predictors are available and valid; assignment uses Euclidean distance in the saved V1.1 transformed geometry, tie break lowest medoid index. No refitting. Cluster summary includes aggregate context/BMI and recorded labels, so B versus C compares representations, not an isolated causal effect of personalization. Record query length and sensitivity analysis with context stripped as exploratory only. Missing/invalid profiles are tested separately; do not impute data merely to make B applicable. D vs C is a separate paired gating comparison, not an improved retriever. No historical mixed-age cohort is treated as an individual. The original legacy corpus is for engineering tests only, including pilot relevance to text; clinical support requires separately approved verified primary corpus.

## Pilot sample and review

Proposed 40 authored synthetic cases (10 development, 30 held-out). Development and test pairs/families are disjoint. Held-out set target: 18 complete adult cases with known behavioral fields (primary matched comparison); 6 incomplete/contradictory or evidence-gap cases; 6 age or applicability critical cases. Ensure each domain (diet pattern, activity, sedentary behavior, behavioral support) and negative/unknown examples are represented. These are design quotas, not data or power claims. Freeze IDs, fields, expected behavior, eligibility, case families, source snapshot, tokenizer/chunking, model revision and top-k=5 before scoring. Do not optimize on held-out results. If a case is not answerable, record reason; do not fabricate a relevant passage.

Two independent reviewers preferred, blind to arm and rank, judge all corpus passages for the pilot (small corpus; if expanded, use documented pooled candidates and assess incomplete judgments). Grade 0 irrelevant, 1 contextual, 2 directly relevant to observed domain and educational question. Applicability is a separate label (applicable / uncertain / excluded). Reviewers independently assess claim support and qualification, with adjudication and agreement reported; one reviewer alone is a pilot limitation, not independent double review. No LLM-generated gold represented as clinician consensus. No evaluation data or gold created here.

## Metrics and analysis

Primary: mean case-level nDCG@5 on the predeclared complete answerable matched subset, graded gains 2^grade-1 and log2 rank discount, ideal ranking derived from frozen judgments. Secondary: Recall@5 (grade>=1), MRR (first grade>=1), precision@5, query length; separately report no-relevant-case counts and excluded cases. Compute paired C-A and C-B differences, bootstrap case families for exploratory intervals if enough distinct families; no confirmatory power or significance claim for small convenience fixtures. Report per-case values and uncertainty, not just aggregate. If MiniLM cached revision unavailable, structural fixture tests only; semantic metrics remain null.

D vs C: applicability violation count/rate among outputs, critical-case violations, appropriate abstention, coverage on answerable cases and unsupported claim counts with explicit denominators. Report abstention and error separately; never count blanket abstention as success. Claim evidence-ID validity is referential integrity only; independently assess supported / contradicted / insufficient evidence. Zero observed critical violations is an engineering pilot gate, not clinical validation. No actual LLM metrics from deterministic output. No BERTScore as clinical quality.

## Implementation sequence and approval gates

1. P1 finalize design and targeted related-work review; approve case allocation, comparator and rubric.
2. P2 create typed profile contract, distinguish observed/context/unknown/invalid, transparent topic mapping, synthetic development fixtures only; tests.
3. P3 preserve source registry and exact passage identity; separately review official source selection, versions, rights and population conditions before corpus upgrade.
4. P4 implement matched retrieval arms, freeze corpus and cases, obtain independent labels; run only approved cached embedding model. No paid API.
5. P5 implement educational output and applicability checks, explicit abstention, adversarial fixtures. No medical prescriptions, weight targets, diagnostic claims, or individualized treatment.
6. P6 report paired metrics only if genuine prerequisites met; otherwise null and blocker. P7 document V2 separately from frozen V1.1.

Owner review still needed for exact pilot allocation/metric, any clinical corpus upgrade and any model change. The user's agreement to proceed with the roadmap is not blanket authorization of these detailed experimental choices. No source or model changes are made here.
