# Protocol change log — Pose-Trust II

- v1.0 first draft — Codex REVISE: D precision conflict; C must exclude dev; define integer risk constraint, zero-accept; threshold-fitting leak test; D validation/tie rules.
- v1.1 revised — Codex APPROVE; frozen before any Phase II analysis.

## Post-run changes (no protocol/statistical change)

- After the pre-registered run, `evaluate_stress.py` was extended only to write two consolidated CSV views (`stress_bootstrap_summary.csv`, `stress_contrasts.csv`) from the already-computed bootstrap JSON and to name bootstrap-mean columns explicitly. The script was rerun; all metrics, bootstrap draws and CIs are unchanged (seed fixed). No thresholds, α, exclusions, λ, endpoints, tolerances or data were changed.
- This change occurred after the pre-run commit, so `manifest/SHA256SUMS.txt` refers to the pre-run code snapshot; the final code/results checksums are in the branch-root `SHA256SUMS.txt` added with the results commit.
- Hard validation (`stress_validation.json`: 2400/2400 ok, max |ΔMSSD|=0; `clean_precision_validation.json`: 480/480 ok, max |Δscore|=0) passed before any stress evaluation. Cross-precision report is report-only (max score diff 3.49e−9; selected/rank/stage/τ acceptance diffs all 0).

## Post-result independent audit fixes (no outcome change)

Independent subagent (`independent-audit-ii`) reproduced all C/D numeric results (68/68 calibration thresholds, all D point metrics and 10,000 paired-scene bootstrap draws) and raised only protocol-compliance gaps:
- leak test did not cover all 68 folds or blank held-out labels; expanded to 17 scenes ×4 alphas with blank `hit`, checking per-key acceptance vectors;
- `run_stress_c.py` loaded `gt` via `frame()` before selection; changed selection to read `observation()` (depth/mask/K only), load GT via `frame()` strictly after chosen pose; predictor-clean likewise;
- `validate_stress.py` now asserts empty `score` for no-output, 480 unique clean keys and key-set equality; report wording changed to "risk point estimate did not increase, all CIs cross 0".
After these edits, D was rerun with the final code to separate files and compared field-by-field (all non-timing fields equal): stress 2,400 rows max |Δscore|=0, max |ΔMSSD|=0, all selected/rank/stage/hit equal; clean 480 rows score/mssd max diff 0. Validation and tests were rerun; all pass. `eval/post_audit_recheck.json` records this.

## Post-result Codex audit and auxiliary fix

Codex result-stage audit was retried after the quota reset and returned **FINAL_REVIEW_PASS** (for the 87e9fc4 exploratory main results and protocol compliance). Non-blocking notes included normalizing the auxiliary `wrong_per480` bootstrap by each draw's actual request count rather than raw W. This was fixed in `evaluate_stress.py`; affected bootstrap/contrast CSV fields were regenerated and audited; main risk/coverage/AUROC and conclusions unchanged. Added an unequal-scene-size regression test; tests now 8 passed. Other notes (key-based alignment and minor validator/README wording) were reviewed: the bootstrap uses key-indexed arrays; README uses fresh output paths for re-runs.
