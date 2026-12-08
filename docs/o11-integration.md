# O11 — Offline integration and notebook smoke

The integrated CLI uses real validated source data, the existing KMedoids and LogisticRegression models, O06 metrics, actual historical guideline text and a deliberately nonsemantic SHA-256-vector fixture. It uses local untrained Punkt for structural tests, no model weights, no real Gemini/BERTScore, no medical claims. The synthetic adult probe tests the mock success branch even if all real cluster aggregates contain minors. Actual cluster retrieval is also exercised independently of generation gating. Fixture results are not retrieval relevance scores.

An explicit embedding mode distinguishes the fixture index from the local semantic index; loading one as the other is rejected. The default notebook remains local_semantic, requiring trusted cached MiniLM revision and English Punkt. The fixture path uses a separate directory and labels result metadata. No model switch in the research pipeline.

Run in the core environment from root:
    python -m scripts.integration --output-dir artifacts/runs/integration-01
    python -m scripts.notebook_smoke --run-id notebooks-01

Both paths require new output locations. CLI writes source-bound stage outputs, full ML evaluation, cluster summaries, fixture retrieval, mock results, null LLM evaluation, synthetic probe and hash inventory. Notebook smoke executes all four canonical notebooks (does not rewrite them) with explicit fixture mode and verifies artifacts, source identity and evaluation status. CI uploads selected compact reports. Do not describe this as live semantic/LLM validation or a clinical system. Original report/data and research model choices are untouched. Existing local semantic artifacts without embedding_mode require a fresh index; no silent overwrite. Fixture-only test results are not used as model quality metrics.
