# Phase III eval outputs

- `mask_quality.csv` + `pred_masks/` — all 480 lossless predicted masks, per-file SHA256, prompt bbox, areas, IoU/recall/precision/area ratio, empty/missing flags.
- `gt_control_scores.csv` — new GT-mask C-arm control (original Predictor precision); must equal Phase II clean baseline.
- `predmask_C_scores.csv` — predicted-mask C-arm scores.
- `predmask_validation.json` — hard validation result (must `ok=true`).
- `predmask_summary.csv`, `predmask_contrasts.csv`, `predmask_point_contrasts.csv`, `predmask_bootstrap_summary.csv`, `predmask_results.json`.
- `predmask_transitions.csv` (GT→pred 3-state), `predmask_hit2x2.csv`, `predmask_by_scene.csv`, `mask_quality_summary.csv`.
- `mask_generation_meta.json`, `run_metadata.json` — model/runtime/hashes.
- `predmask_validation.json` — required before evaluation.
