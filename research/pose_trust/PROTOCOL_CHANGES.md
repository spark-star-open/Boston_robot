# Protocol change log

- v1.0 draft: 2026-12-22 — initial proposal; Codex verdict REVISE.
- v1.1 revised: 2026-12-22 — corrected 158 residual set and historical-cache reanalysis, frozen threshold and signals; Codex verdict REVISE (minor).
- v1.2 final (committed): 2026-12-22 — output-conditioned primary random baseline; zero-acceptance rules; explicit missing-signal/coverage and leakage tests; eligibility order; attribution wording. Codex verdict APPROVE.

No protocol change after seeing new evaluation results. Current file hash is recorded in manifest/SHA256SUMS.txt.

## Implementation-only correction after the first A run (2026-12-22; protocol unchanged)

After the first `evaluate_risk.py` run and before writing REPORT.md, I found a derived-field bug in `primary_summary`: the per-scene `rand_s` stored the expected *correct rate* `C_s/O_s` instead of the expected *risk* `1-C_s/O_s`. Therefore two derived fields in `risk_primary.json` were wrong: `scene_equal_random_out` (reported 0.6274 instead of 0.373...) and `scenes_with_positive_output_baseline_delta` (computed from wrong sign). The global primary numbers (`risk`, `random_out_risk`, `delta_out_pp`), `random_risks()`, `per_scene.csv`, bootstrap and MC did not use the wrong field and were already correct. This is a code-to-protocol correction, not a protocol/definition change: fixed the per-scene risk definition and reran the deterministic script. The main outcome is unchanged.

## Pre-registration execution deviations (must be disclosed; not silently repaired)

1. **B pre-run consistency check order (2026-12-22):** protocol §3 required the shared-runner vs `Predictor.predict` comparison (≥8 cases, ≥4 objects, both arms) **before** the full 158 run. It was actually run after the full run (B full 13:55:31–14:01:57 and summary 14:02:16; validator 14:02:19–14:03:21) because the validator depended on the completed JSONL and `run_residual.py` intentionally refused partial runs. Post-hoc comparison passed 20/20 (10 cases/10 objects), and an independent audit repeated it, but this **cannot retroactively satisfy the pre-run requirement**. B is retained as a supplementary result and the report states this deviation explicitly.
2. **B timing granularity:** the runner stored shared PPF match time, shared initial-feature time, and each arm's combined selection+refine+score time. It did **not** separately record refine time vs score time as protocol §3 requested. After the fact we do not fabricate sub-timings; totals are reported. This does not affect any correctness/success outcome.
3. **Protocol heading residue:** `protocol.md` freezes the content under the heading “protocol v1.0 (REVISED — submitted for pre-run approval)”, while commits and records call the final version v1.2. The frozen file is intentionally left untouched; its SHA-256 and the pre-run tag are authoritative. This is a labelling issue only.

## Additional implementation-only corrections after the first A results / first Codex result audit

- **Bootstrap coverage at zero acceptances:** `evaluate_risk.bootstrap` previously marked `coverage` NA for bootstrap draws whose total acceptances were 0. Protocol says only risk/ΔR are undefined there; coverage must be `asum/nsum = 0`. Fixed and covered by `tests/test_risk_formulas.py::test_bootstrap_coverage_defined_for_zero_accept_draws`. Actual A had 0 invalid draws, so published A numbers did not change.
- **Figure fixes (after result audit):** `make_figures.py` (i) label for "accept all outputs" now uses 5,964 outputs (38.01% risk) rather than 6,085 requests; (ii) signal plot tie-break now uses the actual key `(-confidence, key)` instead of a stale loop variable. Figures regenerated. The authoritative signals table is `eval/risk_signals.csv` and did not change.
- **Clarified bug-fix scope:** the earlier `rand_s` bug affected logic of two derived fields; only `scene_equal_random_out` changed numerically (0.6274→0.3726 in the first run’s log); the `scenes_with_positive...` field was 17 before and after. `PROTOCOL_CHANGES.md` earlier said both were wrong numerically; precisely, their calculation logic was wrong, but only one value changed on this data. Main risk, random baseline, bootstrap, MC, per-scene were unaffected.
- **Extra after-review sensitivity (not pre-registered):** same-scene-same-object random baseline gives random risk 31.12%, improvement 24.09 pp vs observed 7.03%. Reported only as exploratory in REPORT.md; not part of confirmatory claims.
