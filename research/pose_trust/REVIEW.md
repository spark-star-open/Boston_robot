# Review & verification record

- **Pre-run protocol reviews (Codex CLI, gpt-6.3-astra, read-only):**
  1. v1.0 draft → `REVISE`: discovered that the preliminary 276 “unused” set missed 118 prior-experiment keys (history, Imp2D3D, Xuzhenpeng primary/replication); proposed historical-cache reanalysis + 158 residual supplementary check.
  2. v1.1 revised → `REVISE`: corrected primary random baseline to output-conditioned same-scene sampling; zero-acceptance rules; missing-signal handling; eligibility order; attribution wording.
  3. v1.2 final → **`APPROVE`**: protocol SHA-256 `903046a54066c5387fba755d550d72a2e8ff696e24e52fcdb5727d1bfc4ffb6e`; pre-run commit `3c3cbb947e871514b6a8a581129877c119d64b32`, tag `pose-trust-protocol-v1`; committed and pushed before replay/results.
- **Result audit (Codex, read-only):** independently recomputed A/B headline numbers, bootstrap, signals, leakage; verified 20/20 Predictor consistency. First result review `REQUEST_CHANGES` for: disclosed B validation-order deviation, two figure bugs, report wording, zero-accept bootstrap coverage, regression test coverage, metadata/README.
- **Fixes applied:** disclosed B execution deviation; fixed figure baseline denominator and tie ordering; tightened claims; fixed bootstrap coverage on invalid draws (actual A had 0 invalid draws); added real-cache leakage/acceptance/ordering regression tests; fault injection confirmed the tests catch `>=`→`>` and tie-by-hit faults; updated README/metrics.
- **Final result review (Codex, read-only):** **`FINAL_REVIEW_PASS`** — no remaining blockers.
- **Independent subagent audit:** **`AUDIT_PASS`** — independently reproduced main risk/coverage, random baselines, bootstrap intervals, residual paired table & CI; confirmed no truth leakage and correct shared candidate pool.
- **Protocol/result caveats:** B did not complete its pre-run validation in the required order (disclosed in PROTOCOL_CHANGES/REPORT); B timing did not separate refine vs score (disclosed); A is a historical-cache reanalysis, B is a residual supplementary check, not external validation. `protocol.md` is frozen; its heading residue (v1.0) is documented rather than edited.
