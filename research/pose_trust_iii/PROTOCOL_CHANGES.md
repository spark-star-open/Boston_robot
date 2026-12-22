# Protocol change log — Pose-Trust III

- v1.0 draft — Codex REVISE: R1 oracle disclosure; R2 freeze MobileSAM args/empty rules; R3 hard controls/leakage; R4 bootstrap definitions; R5 save all masks.
- v1.1 revised — Codex APPROVE; frozen before running Phase III.

## Post-run reporting additions (no outcome change)

- After the pre-registered run, `evaluate_predmask.py` was extended only to export two additional views (`predmask_point_contrasts.csv` including point Δhits/Δoutputs; and `delta_hits_per480` as an explicit row in `predmask_contrasts.csv` / point dict). `delta_hits_per480` was already computed in the bootstrap; no metric, seed, threshold, data or statistical definition changed. `evaluate_predmask.py` was rerun; all primary numbers unchanged.
- `predmask_point_contrasts.csv`; `predmask_contrasts.csv` has descriptive CIs; `predmask_summary.csv`, `predmask_results.json` remain authoritative.
- Protocol v1.1 was not edited; its hash remains `bc70f930…54e93e`. Pre-run manifest SHA snapshot is in `manifest/SHA256SUMS.txt`; the final code/results hash list is the root `SHA256SUMS.txt`.
- Post-run figure-only cleanup: risk–coverage curve tie ordering now explicitly `(-score, key)` (same convention as Phase I/II). Figure regenerated; no numeric output in eval changed.
