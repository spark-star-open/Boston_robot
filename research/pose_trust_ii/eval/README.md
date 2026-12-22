# Phase II eval outputs (created after protocol commit)

- `calibration_summary.csv` — one row per α: pooled accepted/correct/wrong, risk, coverage, excess over α, zero-accept/failed scenes, over-α scenes, worst scene risk, finite threshold range.
- `calibration_thresholds.csv` — 4 α × 17 held-out scenes: threshold, training accepted/wrong, held-out accepted/correct/wrong/fallback.
- `calibration_controls.csv` — Phase I frozen τ* and accept-all-outputs descriptive baselines.
- `calibration_results.json` — full machine-readable C output.
- `stress_C_scores.csv` — 5 conditions × 480, C arm selected set, rank/stage, final score, MSSD, hit.
- `stress_validation.json`, `clean_precision_validation.json` — hard validation (must both be `ok=true`).
- `clean_precision_compare.json` — stress-precision vs Predictor-precision clean differences (report only).
- `stress_summary.csv`, `stress_contrasts_point.csv`, `stress_by_scene.csv`, `stress_results.json` — frozen-τ metrics, contrasts, per-scene and bootstrap.
- `clean_predictor_scores.csv` — 480 Predictor original-precision clean C-arm validation outputs.

No dev rows enter C. The stress-C score file is new inference; all other input is frozen.
