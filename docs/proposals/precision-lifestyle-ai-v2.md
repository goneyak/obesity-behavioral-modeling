# Proposed V2: Precision Lifestyle AI

Status: proposal for owner review, not approved implementation. Prepared 2026-12-08. The current O01–O12 code audit continues unchanged; no model substitution, new dataset ingestion, paid API, or historical output replacement is authorized by this draft.

## Research question

Does explicitly representing observed lifestyle characteristics and applicability constraints improve evidence retrieval and the factual support of educational obesity-management information compared with the existing cluster-summary RAG and a generic-query baseline?

This is a study of retrieval, information quality, and system behavior, not a study of causal risk factors, incident obesity, optimal treatment, or intervention effectiveness. The original cross-sectional classifier remains a reproducible secondary experiment, not a clinical risk calculator or intervention selector.

## Evidence and dataset limitations

- UCI Obesity Levels dataset: 2,111 rows, 17 attributes. The source reports 77% synthetic SMOTE data and 23% survey data from Mexico, Peru and Colombia. The repository CSV has no per-record origin/parent IDs; exact grouping cannot rule out synthetic-family leakage. Do not extrapolate to real population prevalence or generalize to patients. Source: https://archive.ics.uci.edu/dataset/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition
- Original data paper describes ages 14–61 and a cross-sectional survey with BMI-derived labels. https://pmc.ncbi.nlm.nih.gov/articles/PMC6710633/
- NICE NG246 supports person-centered, non-stigmatizing, age-appropriate behavioral care and individualized needs/preferences: https://www.nice.org.uk/guidance/ng246/chapter/Behavioural-overweight-and-obesity-management-interventions and https://www.nice.org.uk/guidance/ng246/chapter/General-principles-of-care
- The repository's adapted WHO/CDC/AHA text is a secondary educational corpus without exact recommendation provenance. Do not claim primary guideline grounding until source versions and applicable rights are verified. A separately approved corpus upgrade would use versioned official guideline sections with links and population qualifiers; no new corpus added by this proposal.

## Architecture proposal

1. Validated existing dataset -> retain exploratory KMedoids and leakage-controlled Logistic Regression as reference experiments.
2. Profile extraction: typed observed behavioral values and categorical labels, demographic/context indicators kept separate. Preserve source row/cluster provenance and missingness. A cluster center is not an individual, and a mean is not necessarily an admissible individual category. Summaries include distributions, size, uncertainty and limitations. No inference of causation from coefficients or clusters.
3. Behavior-to-evidence mapping: a small transparent dictionary of observed domains (food pattern, vegetable frequency, activity, technology use, drinking/smoking, transportation) to retrieval topics. Separate context (age, family history) from actionable behavior; do not imply personal responsibility or infer absent medical history. Questionnaire values are ordinal/encoded responses, not precise daily hours or liters absent verified source definitions.
4. Applicability gate: adult-only educational example outputs (age known >=18) for initial prototype; unknown age or minors abstain from individualized output. Missing comorbidities, eating-disorder history, pregnancy, disabilities, preferences or medications are unknown, not false. No medication selection, calorie targets, weight-loss goals, diagnosis, or quantitative causal benefit claims. Out-of-scope profiles or evidence gaps receive explicit abstention.
5. Retrieval: compare generic query, existing cluster summary, and structured profile/topic query. Same corpus snapshot, same embedding model/revision and top-k, identical case set. Preserve exact text, source section ID, version/hash, query and rank. Distinguish no evidence from model failure; no retrieval score treated as clinical confidence. No need to switch embedding or LLM yet.
6. Output: structured educational option, observed domain, supporting source passage/citation, applicability status and missing-information caveat; optional Gemini paraphrase only with separately authorized provider execution. Current paid API exclusion means deterministic templates and mock outputs only. No claim of real LLM evaluation.
7. Evaluation: independent relevance labels and citation judgments (not retrieval output as gold), matched-case comparisons, safety and robustness tests.

## Proposed evaluation protocol (requires review before execution)

Use a small predeclared pilot of 30–50 synthetic scenario profiles, explicitly labeled as authored test fixtures, not actual patient data. Include representative adult behavior combinations, sparse or contradictory fields, minors, unknown age, missing context and no-match evidence. Freeze the corpus version, case list, rubric, top-k and model revision before scoring. Keep development cases separate from final evaluation. Reviewers label relevant sections and applicability independently of candidate outputs; record reviewer identity/uncertainty and resolve disagreements without silently changing gold.

| Comparison / metric | Interpretation |
| --- | --- |
| Generic query vs current summary vs structured topic query | Isolate information representation, keeping retriever/model/corpus constant |
| Recall@5, nDCG@5, MRR | Independent relevance judgments; report denominators and uncertainty, not yet measured |
| Citation support rate, unsupported claim rate | Claim-level evidence review; relevance does not imply entailment |
| Applicability violation rate | Age, contraindication/context/unknown checks on educational output |
| Correct abstention and coverage | Report separately for answerable and unanswerable cases; avoiding all answers is not success |
| Profile sensitivity | Paired cases differing in one behavior/context field; expected topic changes and inappropriate output changes |
| Cluster stability | Existing KMedoids bootstrap/seed sensitivity and descriptive distributions; any change to distance/encoding or model requires owner review |
| Classifier | Preserve corrected group-isolated internal evaluation as secondary; not incident risk or selector of intervention |

All numerical results remain pending; no target metrics invented. A first acceptance gate is zero observed violations on the predefined critical safety fixtures, not proof of general safety. BERTScore may remain a descriptive historical similarity metric, not clinical quality evidence. Paired quantitative comparisons and reviewer agreement are planned, not measured.

## Minimal build roadmap

V2-01: approve research objective, adult-only initial applicability gate and evaluation design. Finish O01–O12 baseline audit without rewriting history.
V2-02: profile contract and transparent topic mapping; local fixtures and tests, no new dataset.
V2-03: source registry and passage provenance; existing corpus for engineering test only. Owner review required before adding official source corpus or changing source strategy.
V2-04: matched retrieval comparison and independently labeled cases; preserve existing MiniLM model subject to availability. No paid APIs.
V2-05: deterministic evidence-linked educational output and abstention; mock LLM adapter. Evaluate retrieval/support/robustness; do not report live model performance.
V2-06: publish separate V2 results and limitations, reproducible example output, architecture and test artifacts.

## Decisions needing owner review

1. Adopt behavioral evidence retrieval as the main V2 research question; keep classification as secondary.
2. Restrict initial recommendations to synthetic adult educational examples, not patient care.
3. Add independent retrieval/relevance and evidence-support evaluation in addition to historical BERTScore.
4. Consider versioned primary guideline sources in a later separately approved corpus upgrade; retain existing source and model choices until then.

No changes to existing model, target, notebooks or evaluation artifacts in this proposal. No commercial inference or new source files. The proposed work is deliberately separate from the baseline audit.
