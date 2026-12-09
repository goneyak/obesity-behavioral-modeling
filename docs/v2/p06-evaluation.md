# P6 — Independent evaluation: arithmetic and readiness

P6 implements metric arithmetic, not a completed independent evaluation. Current inputs are explicitly development-only, nonsemantic and engineering-only. No held-out cases or genuine qrels are created. The pure metric helpers are tested with artificial IDs, labels and rankings, never used to score the current corpus. Independent judgments, model and corpus provenance cannot be established merely by a JSON declaration.

- Complete graded qrels (0/1/2) must cover the passage universe; reject unjudged passages, duplicate rankings, unknown IDs and invalid grades.
- nDCG@5 uses exponential gain and log2 discount. Recall@5 and precision@5 use grade>=1; precision uses fixed denominator 5; MRR@5 uses first relevant hit within five. No-relevant cases explicitly excluded from the primary paired means, not counted as failed rankings. Zero relevant denominator is undefined (null).
- C-E paired contrasts require identical case IDs and qrels for both arms. No silent intersection. Family/ID leakage validation is available for future frozen cases. No confidence intervals or significance claims yet.
- Output arithmetic distinguishes answerability, abstention, errors, independently judged claim support and applicability. Denominators are answered outputs for violation rate, judged claims for support/unsupported, unanswerable cases for appropriate abstention, answerable cases for coverage/unnecessary abstention. Errors are not abstentions; zero denominators yield null. Critical violation counts are separate. Artificial labels are not clinical adjudications.
- Readiness CLI recomputes the P5 structural report, verifies identical results and rejects non-null semantic scores on fixture outputs. Writes explicit blockers and null metrics; no evaluation over the development corpus.

Prerequisites: authorized versioned corpus and recommendation-level source review, verified cached MiniLM revision, tokenizer-aware C/E information parity without truncation, frozen held-out cases/families, independent blinded passage relevance and claim/applicability judgments. Reviewer identity, disagreements/adjudication and frozen qrels are still operational tasks, not implemented independent review. P7 may document a structural prototype but cannot close these research gaps by claiming successful semantic/clinical evaluation.

Run after P4/P5:
    python -m v2.evaluation --retrieval-report artifacts/runs/v2-p04-01/matched_retrieval.json --applicability-report artifacts/runs/v2-p04-01/applicability.json --output artifacts/runs/v2-p04-01/evaluation.json

Six tests cover analytic arithmetic, invalid judgments, paired alignment, split leakage, output denominators and actual readiness artifact. CI persists the readiness report. No model or source change, paid API or medical recommendation.
