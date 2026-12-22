# Pose-Trust II protocol v1.1 — cross-fitted empirical risk targeting and mask/depth-stress transfer

**Status:** post-hoc follow-up extension of Pose-Trust I (2026-12-22); submitted for pre-run approval. Data were already examined in Phase I; this is explicitly **exploratory / not independent validation**. No new data download.
**Baseline:** `research/pose-trust` @ `d8215757e582273f4889f85eaef0317bb9b27c78` (tag `pose-trust-results-v1`), main `bcb7f67`. Old branch/tags/results are read-only.
**After approval:** create `research/pose-trust-ii` from the Pose-Trust I HEAD, add only `research/pose_trust_ii/`, commit/tag/push protocol+manifest+code **before** running new analyses.

## 0. New questions and non-goals

Phase I found the frozen τ*=0.8232011479415311 gives 7.03% risk at 38.82% coverage on 6,085 cached C requests, but risk is heterogeneous (worst scene 22.75%; object 26 50%); on 158 residual instances the same τ* gives 30% risk. Two follow-ups:

- **C, cross-fitted empirical risk targeting:** select a threshold on **other scenes** to target risk α; what coverage and realized risk on held-out scenes? (17-fold leave-one-scene-out; not a distribution-free guarantee.)
- **D, mask/depth-stress transfer:** re-run the main C arm on the 480 main-test instances under the five existing perturbations (clean, erode2, dilate2, right3, drop30) to recover **final score** (old `preselection_decisions.csv` stores hit/rank/stage/mssd/selected but no score) and evaluate the frozen τ* / ranking.
- Not claimed: predicted masks, external validation, official BOP, robot safety. Both C and D are post hoc on previously examined T-LESS data. Prior known: score-Top5 hits under the five existing stress conditions are 230/238/213/233/231 of 480 (`preselection.csv`). We have not computed C-arm stress risk/confidence.

**Input hashes (already checked, to be repeated in manifest):**
- `research/pose_trust/eval/panel_C_scores.csv` `75cec36723583d52f16e0f02a3ccd955770380ef1f6e3b569e027c2c06d0820e`
- `ppf_icp/results/reliability/splits.json` `ad9c3f2b1f5bed9a0bb70325c775d6c0a358263283e465f7457c4b3737dea2b9`
- `.../study/stress_results/preselection_decisions.csv` `44cc5b9d7a70bcfb85f848b2b14071fa81b0cc692259042ddf7ad41313267eb8`
- `.../stress_results/decisions.csv` `430f2ce8dc47a0e2f3fb4197049d98583736265e0a1d3229e0255a0683cb35f6`
- `.../stress_results/preselection.csv` `964f92211e4853694858a949ca8c77a62081631083137e208ccfd7e65b5c71c6`
- `.../study/primary/locked.json` `eb5060f175c3cd9d865ba2cc1acb12ae6e82de9ddad88b3531cb8c66ea706c3f`
- `measurements.zip` `884dda8787558b9c2c9b358579980e25afff5c206dad20720792611d834af0ad`
- `research2/evidence.zip` `1f3f16e68e928e1861580ca8b2ebd52599960087bee83092277f312791e5e049`
Manifest will additionally include a full file manifest/digest for `ppf_icp/data/tless/test_primesense` (depth, mask_visib, camera, GT) and `models_cad`/`models_eval` used, and environment: Python 3.12.14, NumPy 2.5.5, OpenCV 4.14.0, Open3D 0.19.0, SciPy 1.18.1; thread env variables as actually run. (These were read-only checks; no new Phase II results yet.)

## 1. Experiment C — cross-fitted empirical risk targeting (no new inference)

**Input & filter:** `research/pose_trust/eval/panel_C_scores.csv` actually has **6,185** rows because it includes 100 dev rows. **Exclude `panel=="dev"` in every analysis**. Assert after filtering: **6,085 unique keys**, scenes 4–20 only, **5,964 outputs**, **121 no-output**, **3,697 hits**. No other filter. Dev never enters any training fold, held-out fold or pooled statistic. Frozen scores and τ* unchanged; each fold refits only t_s.

Rows have `key,scene,object,output (0/1),score_final,hit` from the fixed C arm. Acceptance at t: `output==1 and score_final>=t` (ties included); use `evaluate_risk.acceptance_mask` where possible. `hit` is used only for (a) threshold selection on **training** scenes, (b) held-out/readout evaluation. `score_final` is the only ranking variable.

**Fold/threshold rule (C):** for each α ∈ {0.05, 0.10, 0.15, 0.20} and each held-out scene s among the 17:
1. Training rows = all rows from the other 16 scenes (output and no-output both included in denominator). Candidate thresholds = unique finite final scores among **training outputs**.
2. For every threshold candidate t, accept training outputs with score≥t (**all ties included as a group**); compute A(t), C(t), W(t)=A−C. Walk **all candidates**, never stop at first violation because empirical risk is not monotone. Constraint is checked by **integer cross-multiplication**: with k∈{5,10,15,20}, require `100*W <= k*A` and `A>0`.
3. Choose the feasible candidate with maximum A(t); tie-break by larger t (more conservative). If **no feasible training threshold**, set t_s=+∞ (fallback: accept none in that fold). Count such training-fallback folds separately.
4. Apply only this t_s to held-out scene s: accept output and score≥t_s. A **finite** t_s can still yield zero held-out accepts; count those separately from training fallback. Zero held-out accepts: coverage=0, risk=NA.
5. Pooled across held-out scenes: `R_pooled = ΣW / ΣA`, `C_pooled = ΣA / 6,085`; if ΣA=0 risk=NA. Report per α: A, W, risk, coverage, `100*(R_pooled−α)` pp, number of scenes with held-out risk>α among risk-defined scenes, valid-scene count, zero-accept scene count, worst-scene risk (only defined), threshold min/median/max over **finite** thresholds, training-fallback count, and per-scene training A/W and held-out A/W. This is descriptive; the data were already examined in Phase I, training folds overlap, thresholds are label-adaptive, four α are multiple working points. No ordinary binomial / independent-fold claim. We will not add formal significance tests; any bootstrap must distinguish fixed fitted decisions from refitting the whole threshold selection (if used, label descriptive).

**Controls:** same pooled metrics for the original frozen τ*, and an "accept all outputs" descriptive baseline. An in-sample threshold on all 17 scenes may be shown only labelled in-sample context.

**No dev, no retuning, no post-hoc α/definition, report all four α. Do not say "risk-controlled guarantee"; title term is cross-fitted empirical risk targeting.** If pooled risk exceeds α, report it exactly without euphemism; if pooled≤α but worst scene>α, say so.

## 2. Experiment D — C-arm risk–coverage under mask/depth stress (new inference)

**Inputs:** local T-LESS data; fixed **480** instances = `ppf_icp/results/reliability/splits.json["test"]`; weights (0.6,0.2,0.1,0.1); exact perturbation from `ppf_icp/experiments/stress.py::perturb` for `clean, erode2, dilate2, right3, drop30`; selection/refinement/verification semantics from the existing stress/predict code. The 480 are already part of Phase I; stress inputs are new conditions.

**Critical precision rule (from review):** old stress (`stress.py:47–63`) uses **float32-cast scene normals**; `Predictor`/`evaluate` use **original precision normals**. They differ (example 09_0217_02: stress score 0.6093706727012607 vs Predictor 0.6093706761924432, ~3.49e−9). Therefore:
- **D main experiment** (5 conditions ×480) uses the **stress precision** pipeline throughout (same as `shortlist_stress.compare`/`stress.match`): one PPF match per instance, C-arm shortlist = top5 by initial score (stable argsort; ties earlier candidate), refine those five with `refine_visible` robust (`predictor.model[:4000]`, normals[:4000], stressed depth/mask), choose pre/robust max by joint score (tie robust preferred, then lower rank). Save `selected` (list), 1-based `rank`, `stage` (`robust`/`pre`; map robust↔post when comparing to Phase I), chosen final **score**, MSSD, hit, condition/key/scene/object. Do **not** refine all 20: only the selected five. 
- Validate all **2,400 = 5×480** against existing `preselection_decisions.csv`: exact unique `(condition,key)` coverage, no missing/extra/dupes; compare `selected`, 1-based rank, stage, hit exactly; compare finite MSSD with absolute tolerance `<1e-6`; both no-output require empty decision fields & hit=0 and one-sided missing is a failure. Also check that no-output has empty score. (Old table has no score, so score is new; do not claim matching it to old.)
- **Separate independent clean validation:** run the same C arm on the 480 clean inputs using **Predictor original-precision normals** (`predict.py` semantics). Compare to Phase I `panel_C_scores.csv` test rows: exact same keys, chosen rank/stage (post↔robust), `selected/kept`, hit; `|MSSD diff|<1e-6` and `|score diff|<1e-9`. This is 480 additional runs. If this or the stress-precision check fails, **stop and keep the failure log**; do not adjust tolerances after seeing outcomes. 
- **Cross-precision report** (no pass/fail requirement; expected numeric differences): compare stress-precision clean vs Predictor-precision clean on 480: max |score difference| over both-output, number of different selected sets/ranks/stages, number of different accept decisions at frozen τ*=0.8232011479415311. D main uses stress-precision internally for all condition vs clean contrasts; the 480 validation is only linkage to Phase I. Report all discrepancies; never mix precisions in a contrast.
- **Primary metrics each condition (denominator 480, no-output auto-reject):** outputs count, accepted, accepted correct, accepted wrong, coverage_total, risk (NA if no accepts), output-conditioned coverage. Apply **frozen τ*** unchanged. Report wrong accepts per 480 requests and its change vs clean. AUROC on all 480 with no-output=−∞, ties average rank; also report output-only AUROC separately (descriptive). Fixed-coverage at 25/50/75%: sort **effective outputs** by `(−score,key)`, take **120/240/360** outputs, respectively; if insufficient outputs report NA. These are ranking-only, not deployable thresholds.
- **Uncertainty (pre-committed, mandatory):** paired **12-scene cluster bootstrap**, 10,000 draws, seed 20261222. Every draw resamples 12 scenes with replacement and uses the **same resampled scene counts for all five conditions**; recompute pooled risk/coverage/AUROC and differences vs clean (only when denominators valid; any zero-accept draw → NA and count invalid). Report 2.5/97.5 percentiles and invalid counts. Intervals are descriptive, not multiplicity-adjusted significance. 
- **Interpretation:** report all five conditions; no dropping adverse conditions; early stop only on hard validation failure. D may show degradation; that is a valid boundary result. Do not claim predicted masks (still GT masks with artificial perturbations) or general depth-missing distribution from one drop30 seed.
- Planning estimate from historical timing (score Top5 mean 0.9424s): 2,400+480 runs ≈45.2 min serial inference, reserve 60–90 min incl training/I/O/GT; not a promise and not an early-stop criterion.

## 3. Leakage, integrity & tests

- C: **threshold-fitting leakage test per fold**: replace/blank **all held-out labels** in that fold; rerun the threshold selection from candidate construction (score/output only for candidate ordering; labels only training); assert selected threshold t_s, fallback status, and per-key acceptance decisions for all keys are unchanged. Final metrics may change; other folds may change; only that fold's fit decision is tested. No threshold/label should influence features or acceptance from held-out labels.
- D: separation: observations are read through `predict.observation`/`sampling.frame`; choose pose from depth/mask/K/features only; compute MSSD/GT evaluation only **after** choice. Tests must exercise actual `acceptance_mask` / score selection functions; include threshold equality, tie/order, no-output. Reuse Phase I `confidence.weighted_score`, `choose_from_kept`, `observable_signals`, `evaluate_risk.acceptance_mask` where applicable (no duplicate semantics). No `stress.validate` exists; our new validation functions live in `research/pose_trust_ii/`.
- Reproducibility: record code SHA, Python 3.12.14, NumPy 2.5.5, OpenCV 4.14.0, Open3D 0.19.0, SciPy 1.18.1, thread env; file manifest for T-LESS data (`test_primesense` depth/mask/scene_gt/scene_gt_info/camera; models_cad/models_eval) + all input SHA above; random seeds. Protocol/commit/tag/push before running; no modification old branch/tag/main. No extra reruns to burn budget; one deterministic run each. All outcomes reported (negative allowed); no post-hoc threshold/α/condition changes.

## 4. Prohibited claims

- No distribution-free/conformal/robot-safety guarantee; LOSO pooled ≤α does not mean every scene meets α; 17 different thresholds are not one validated deployed threshold; high AUROC is not calibrated probability; artificial GT-mask perturbation does not prove robustness to real predicted segmentation; one drop30 seed is not all depth-loss distributions; Phase II is not independent external validation.

## 5. Deliverables (new directory only)

```
research/pose_trust_ii/
  README.md  protocol.md  PROTOCOL_CHANGES.md  REVIEW.md
  manifest/{sources.json, tless_manifest.csv, SHA256SUMS.txt}
  run_stress_c.py
  evaluate_calibration.py
  evaluate_stress.py
  tests/
  eval/{calibration_summary.csv,calibration_by_scene.csv,calibration_thresholds.csv,
        stress_C_scores.csv,stress_summary.csv,stress_contrasts.csv,clean_precision_compare.csv}
  figures/{calibration.png,stress_risk_coverage.png,stress_per_scene.png}
  REPORT.md
```
New branch `research/pose-trust-ii`; push protocol commit/tag before running C/D; after results commit+push. Read-only reuse Pose-Trust I code.
