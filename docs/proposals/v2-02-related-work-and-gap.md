# V2-02 — Targeted related-work review and refined research gap

Date: 2026-12-08. Design-only supplement to [V2-01](v2-01-pilot-protocol.md); proposed changes require owner review. Frozen V1.1 remains unchanged.

## Search scope and limitations

Targeted web literature search on obesity/lifestyle phenotyping, personalized obesity RAG and AI prompts, medical guideline retrieval and patient-context effects, clinical applicability and abstention. Search strings included "obesity lifestyle behavior phenotyping clustering UCI obesity dataset personalized intervention retrieval augmented generation research", "personalized obesity lifestyle intervention retrieval augmented generation large language model guideline behavioral profile study", "patient context medical retrieval augmented generation query rewriting clinical guideline patient specific retrieval benchmark relevance", and "clinical guideline RAG counterfactual patient vignettes contraindication missing information abstention evaluation benchmark guideline applicability". Selected directly relevant primary studies, peer-reviewed reviews and a trial protocol from publisher/PubMed/PMC/ACL search results. Abstracts and available indexed article passages were reviewed, not all full texts. This is a targeted narrative scan, not systematic review, exhaustive database search, risk-of-bias assessment or proof of novelty.

## Related work and implications

| Study | Design / contribution | Implication for V2 |
| --- | --- | --- |
| [Phenotype-tailored lifestyle intervention (2023)](https://pubmed.ncbi.nlm.nih.gov/37007741/) | Nonrandomized 12-week proof-of-concept trial, 165 assigned participants; tailored interventions based on physiological and behavioral phenotype tests. | Phenotype-based intervention is established. UCI questionnaire features are not equivalent to clinically measured phenotypes. Do not claim treatment efficacy. |
| [Identification of Clusters in a Population With Obesity (2025)](https://medinform.jmir.org/2025/1/e64479) | Maastricht Study secondary analysis, 4,128 individuals with abdominal obesity, 2,971 variables; three clusters. | Exploratory obesity clustering is not novel. V1.1 weak silhouette does not establish clinical phenotypes. |
| [Deep Phenotyping of Obesity (2025)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12373304/) | EHR temporal modeling of 32,969 people, 53,688 pre-pharmacotherapy periods; longitudinal representations and clustering. | Rich clinical phenotyping requires data beyond the existing cross-sectional CSV. |
| [Personalized AI Prompt Generator and ChatGPT for Weight Loss (2026)](https://doi.org/10.1007/s41347-026-00618-2) | Randomized trial, 160 adults; personalized prompt generator based on 111 assessment variables versus structured manual ChatGPT guidance. | Structured personalization is not novel; this pilot cannot compete with clinical outcomes or the breadth of data. |
| [Evidence-weighted knowledge framework with path-aware reasoning (2026)](https://pmc.ncbi.nlm.nih.gov/articles/PMC13646055/) | Lifestyle knowledge graph from over 170,000 PubMed abstracts, weighted evidence chains and path-based retrieval. | Evidence-weighted personalized lifestyle guidance already exists. Do not propose a knowledge graph merely to claim novelty. |
| [BETTER4All clinical trial protocol (2026)](https://doi.org/10.1111/obr.70243) | Planned multicentre obesity intervention: participant context, causal models, guideline retrieval and LLM-based implementation planning. Protocol, not trial outcome. | Direct conceptual overlap. Differentiate by focused reproducible retrieval/applicability experiments, not broad personalized AI architecture. |
| [MIRAGE / MedRAG (ACL 2024)](https://aclanthology.org/2024.findings-acl.372/) | 7,663 medical QA questions from five datasets; 41 RAG combinations. | Mature medical QA benchmark; task-specific relevance is different from multiple-choice answer accuracy. |
| [Clinical Context Variables Collectively Rival Model Choice (2026)](https://medinform.jmir.org/2026/1/e94241/) | Multi-corpus retrieval comparison of context, query format and embedding choice. | Query representation effects already studied; control input information and model/corpus. |
| [CKD RAG and GraphRAG guideline decision support (2026)](https://pmc.ncbi.nlm.nih.gov/articles/PMC13735396/) | Patient vignettes; independent nephrologist retrieval relevance review for a stratified subset. | Separate retrieval assessment from response quality; expert review is not a new concept. |
| [Behavior Change Content and Implementation of LLM Conversational Agents (2026)](https://www.jmir.org/2026/1/e89190) | Scoping review of 38 studies; incomplete reporting of prompts and safety mechanisms; limited sustained clinical evidence. | Transparent implementation, failure analysis, and reporting are useful contributions, not demonstrated clinical benefit. |
| [Guideline Grounding to Trustworthy Clinical Decision Support (2026)](https://www.mdpi.com/2504-4990/8/11/376) | Scoping review of patient-specific LLM systems; distinguishes supplying guideline content from implementing applicability logic. | Relevance, support and applicability should be tested separately. |
| [When silence is safer (2026)](https://pmc.ncbi.nlm.nih.gov/articles/PMC13631354/) | Review/framework for healthcare LLM abstention; distinguishes unsafe answers and unnecessary refusal. | Report coverage and abstention appropriateness together. |
| [Clinical Safety-Effectiveness Dual-Track Benchmark (2025)](https://www.nature.com/articles/s41746-025-02277-8) | Expert-defined safety/effectiveness rubric with binary explicit contraindications and graded contextual risks. | Safety evaluation is established; domain-specific pilot and controlled perturbations are the defensible narrower contribution. |

## Candidate gap and contribution

The reviewed literature does NOT establish that personalized lifestyle RAG, structured inputs, clinical applicability or abstention are novel. The defensible *candidate* gap is a small, openly reproducible obesity-education benchmark that separates (i) information availability from representation, (ii) relevance from source applicability, and (iii) appropriate withholding from unnecessary loss of educational coverage. A focused comparative study of these factors in one bounded task is valuable for portfolio evidence and hypothesis generation. Novelty for publication requires fuller search and reviewer feedback.

Revised title proposal: **Behavior-Conditioned Evidence Retrieval with Explicit Applicability and Abstention: An Auditable Obesity-Education Pilot**.

Revised question: holding evidence corpus, retriever and observed input facts constant, does structured behavioral topic mapping improve retrieval relevance relative to a same-information natural-language profile, and does an explicit applicability policy change appropriate abstention and educational coverage when relevant context is changed or missing?

## Proposed protocol amendment (not yet frozen)

The original four-arm design has an information-content confound: a generic query, cluster summary and individual profile do not contain identical facts. Retain these descriptive baselines but add a same-information control.

| Arm | Input / role |
| --- | --- |
| A | Fixed generic educational query; context-free baseline |
| B | Historical cluster summary; legacy representation comparator only |
| E | Deterministic natural-language rendering of the exact observed fields used by C, with identical unknown/context semantics |
| C | Structured behavior/topic representation, same underlying observations as E |
| D | C retrieval with explicit applicability decision on retrieved evidence; compare to C before gate |

A/B/C comparisons describe system variants, not a pure representation effect. Primary proposed paired contrast C vs E, secondary C vs A/B. E/C use fixed templates; topic mapping is documented as an additional transformation rather than claiming mere JSON syntax caused effects. Record query length and mapped terms; no new retriever or LLM. Same frozen source corpus, cached MiniLM revision, k=5, case eligibility and reviewer judgments. C/D share ranking and use the same deterministic educational output procedure, differing only in applicability gate. Unsafe ungated output is an internal test fixture, never a user-facing recommendation. If source authority, clinical context or independent labeling is inadequate, output remains abstained and clinical-support metrics not evaluated.

Add paired synthetic perturbation families to the proposed 30 held-out cases, keeping families intact across dev/test. Change a single observed behavior to test relevance response; change age/required context to test applicability; replace known with unknown to test missingness; change irrelevant case identifiers to test invariance. Predefine expected direction or no-change, not a predicted metric. Include qualified/no-answer evidence, and count both inappropriate answers and inappropriate abstention. Use case-family bootstrap only if defensible; small pilot is exploratory.

No actual corpus acquisition, new clinical data, model replacement, paid inference, or research code in this amendment. Keep old text for structural checks only. Before running semantic/clinical-support evaluation, separately approve source registry and usage rights, cached model revision, precise case allocation and independent reviewer plan. If blocked, report null and limitations, not fabricated results.

## Decision requested

Approve/revise the narrower scope, same-information comparator E, proposed paired perturbation families and metric priority (nDCG@5 on complete answerable matched cases, C-E; applicability and coverage separately). Retain previous protocol as historical proposal, not conflicting final plan. After owner review, consolidate and freeze design; P2 profile contract may then proceed with synthetic development fixtures only.
