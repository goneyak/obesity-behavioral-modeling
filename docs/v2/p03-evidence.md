# P3 — Evidence registry and source selection gate

Reviewed 2026-12-09. Source metadata only; no external guideline text acquired, embedded, redistributed or approved. The V1.1 text remains unchanged and is restricted to structural tests. The registry separates source identity, type, version, publication/update dates, scope, rights status and ingestion policy. Passage annotations separate source authority, recommendation identifier/strength, evidence grade, population/context applicability, qualification review and permitted use. Missing grade or applicability is unknown/not assessed, never inferred from authority, similarity or title. No real claim extraction or clinical qualification review has been done.

## Candidate sources and selection rationale

| Candidate | Intended scope | Rights / readiness |
| --- | --- | --- |
| [NICE NG246](https://www.nice.org.uk/guidance/ng246/chapter/Behavioural-overweight-and-obesity-management-interventions) | Adult obesity behavioral support, context and referral | UK-only open content licence; [AI and overseas reuse conditions](https://www.nice.org.uk/reusing-our-content/nice-uk-open-content-licence) require specific review. Do not ingest pending authorization. Published 2025-01-14, update 2026-01-08. |
| [WHO physical activity and sedentary behaviour](https://www.who.int/publications/i/item/9789240015128/) | Activity and sedentary behavior | CC BY-NC-SA 3.0 IGO reported in [publication record](https://www.who.int/publications/b/55501); verify intended use, attribution, share-alike and third-party rights. 2020-11-25. |
| [WHO carbohydrate intake](https://www.who.int/publications/i/item/9789240073593) | Food sources, vegetables, fibre | Document-specific licence and rights review pending. 2023-07-17. |
| [WHO total fat intake](https://www.who.int/publications/i/item/9789240073654) | Dietary fat | Document-specific licence and rights review pending. 2023-07-17. |
| [WHO healthy diet](https://www.who.int/news-room/fact-sheets/detail/healthy-diet) | Supplementary general nutrition | Fact sheet, not a graded recommendation source. Reuse pending. Dated 2026-01-26. |
| [Obesity Canada adult CPG](https://obesitycanada.ca/healthcare-professionals/adult-clinical-practice-guideline/) | Adult obesity-specific education and behavior | Living chapter versions and permission/adaptation/licensing review required. |

WHO [copyright policy](https://www.who.int/about/policies/publishing/copyright) describes CC BY-NC-SA 3.0 IGO use; do not assume all documents or third-party materials share that licence. NICE [terms](https://www.nice.org.uk/terms-and-conditions) and [syndication](https://www.nice.org.uk/reusing-our-content/nice-syndication-api) distinguish AI and international use. Public visibility is not permission to index or redistribute. This is preliminary rights screening, not legal clearance. The three WHO guideline documents are suggested first candidates for a narrow noncommercial pilot; do not assume they cover all eleven behavior fields, behavior support or individual contraindications. Explicitly report coverage gaps (e.g. smoking, alcohol, hydration, comorbidities, preferences), rather than improvise. Official source metadata is not equivalent to individually reviewed recommendation-level evidence.

## Implementation and boundaries

- v2/evidence/source_registry.json: six candidates and exact historical source.
- v2/evidence.py: fail-closed candidate status, strict source metadata, raw historical Git blob checksum and allowed file inventory, existing passage builder and independent annotation envelope.
- test_v2_evidence.py: four tests including real historical corpus, candidate self-approval, wrong bytes and extra document rejection.
- Source registry hash and corpus hash identify the structural snapshot. Existing embedding index remains V1.1 compatible; candidate metadata never reaches retrieval input. No approval can be toggled in JSON; future source onboarding requires code/policy change plus owner approval, document-specific licence evidence, reviewed versioned passages and population/condition rules.
- No evidence grade assigned without original recommendation/evidence tables. No automated assertion that a passage applies to a patient. No clinical generation, real semantic retrieval, model substitution or paid API.

Next P4 may build matched retrieval plumbing with the structural fixture only. Before semantic benchmark or clinical educational output: separately approve the exact corpus and reuse/rights, obtain source snapshots and review recommendation boundaries/qualifiers, freeze held-out case families and independent qrels, confirm cached embedding model revision. Candidate clinical corpus remains unapproved.
