# P5 — Applicability and abstention (structural only)

Consume the exact P4 C-arm results; D preserves the ranking and differs only in the gate. Validate case identity, query hash, source snapshot, fixture mode and exact passage/annotation membership. The C ungated control emits internal evidence-linked placeholder text only, not recommendations. D always abstains for the current unverified engineering corpus. No clinical output is enabled, regardless of rank or profile. Source disqualification is not clinical contraindication. Nonadult/unknown age and invalid/conflicting inputs are separately recorded; reasons are nonexclusive.

A fixed artificial positive-control predicate (preferences_specified=yes and activity_limitation=no, adult, no invalid/conflicting fields) tests the mechanics of condition met/not met/unknown. This is invented solely as a software fixture, NOT a medical eligibility rule. It only produces a nonclinical placeholder. Unknown is never interpreted as absence, and an unapproved source cannot be made eligible by satisfying fixture conditions. No medical treatment targets, clinical paraphrase or LLM calls. Actual rules require source-specific reviewed conditions and an approved corpus.

Output counts describe structural behavior, not safety or clinical quality. All clinical metrics remain null; 100% abstention on unapproved text is not evidence of an optimal safety-coverage tradeoff. The artificial positive control does not establish clinical applicability. Future P6 should assess metrics only with independent frozen judgments and real approved evidence.

Run from root after P4:
    python -m v2.applicability --retrieval-report artifacts/runs/v2-p04-01/matched_retrieval.json --output artifacts/runs/v2-p04-01/applicability.json

Five regression tests cover actual corpus source blocking, artificial positive/negative/uncertain control, no evidence and perturbations, identity tampering, and exclusive output. CI consumes P4 artifact and uploads the P5 report. No existing model or dataset changes.
