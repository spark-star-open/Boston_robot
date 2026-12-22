# Pose-Trust protocol v1.0 (REVISED — submitted for pre-run approval)

**Project:** Can a robot know when to abstain? Risk–coverage and cross-scene reliability of budgeted PPF+ICP pose selection
**Status:** revised protocol v1.1; **no evaluation run has been performed on its new hypotheses**. Draft timestamp 2026-12-22 (Asia/Shanghai).
**Code baseline:** `bcb7f67e9eb2ab54cf7b04686261e3ae3ba5f69b` (`main` of spark-star-open/Boston_robot)
**Working branch (planned, after approval):** `research/pose-trust` (never modify main; only add `research/pose_trust/`)
**Author:** research extension prepared for the team; approval log includes Codex thread on 2026-12-22.

## 0. Relation to previous work and what is new

This is a **historical-cache reanalysis (Experiment A)** plus a **small residual-instance supplementary check (Experiment B)**. We already know from earlier reports that score Top-5 beats votes Top-5 on the 6,085 panel (3,697 vs 3,161; see `ppf_icp/results/research2/audit/all_summary.csv`). The new question is not "which selector is better"; it is:

> After the fixed score-Top-5 pipeline produces a final pose, can an **observable confidence** tell us which outputs to accept, and does it transfer across scenes?

Previously, `trust.py` studied candidate-level degradation/rollback; `study3/prediction` studied candidate ranking; Xuzhenpeng studied candidate-level/run-level gates. **This protocol targets instance-level acceptance of the final output (including fallback and no-output), with a frozen threshold from development and a same-scene random-acceptance baseline.** It must not claim to be the first work on abstention/risk–coverage. It is a pre-specified analysis of an existing cache, not an independent external validation.

We will not run new pose inference for Experiment A. We will only read existing archives. We will not change existing code, figures, `results/`, or other members' work.

## 1. Fixed data versions and definitions

- T-LESS PrimeSense, local `ppf_icp/data/tless` (20 scenes, 1000 images; 30 objects). The main solver is `ppf_icp/experiments/predict.py::Predictor` and its cache semantics are defined by `experiments/evaluate.py`, `experiments/report.py::decision`, `experiments/progressive.py::choose`, and `experiments/stages.py::first_stage`.
- Weights fixed: `w=(0.6, 0.2, 0.1, 0.1)` for features `[3d, iou, depth, coverage]`.
- Success: strict **MSSD < 0.1 × CAD diameter**, using `ppf_icp/src/ppf_icp/mssd.py` with `models_info.json` symmetries (0.5° continuous grid). This is the same metric used in the main reliability line.
- Confidence score of a pose: `w · features`, features produced by `ppf_icp.verification.Verifier` from observation and CAD, with no ground-truth pose/label input.
- **Experiment A evaluation set (fixed):** the 6,085 unique instances in scenes 4–20: test 480 + confirm 400 + holdout 304 + expand 4,901. The `progress/{panel}/outcomes.csv` rows with `arm=="C"` define the fixed base pipeline: initial-score Top-5 → robust ICP → choose best post/pre by joint score (fallback allowed; no candidate ⇒ no output). 
  - Cache sources: `ppf_icp/results/reliability/measurements.zip` (test/confirm/holdout measures) and `ppf_icp/results/research2/evidence.zip` (expand measures and progress outcomes for all panels).
  - SHA-256: measurements.zip `884dda8787558b9c2c9b358579980e25afff5c206dad20720792611d834af0ad`; evidence.zip `1f3f16e68e928e1861580ca8b2ebd52599960087bee83092277f312791e5e049`.
  - Existing C outcomes already show: 5,710 chose robust/post, 254 fell back to pre, 121 have no candidate/no output. These are part of the frozen pipeline definition; we will verify them exactly in replay (see §6).
- **Experiment A development set (fixed):** the 100 dev instances in scenes 1–3 from `ppf_icp/results/reliability/splits.json["dev"]` (first 10 are also `debug`, not separately used). We only use their **observable C final scores and output status** to compute the single frozen threshold. No test/confirm/holdout/expand outcomes are used to choose it.
- **No use of truth labels/variables for confidence or decisions.** Allowed: joint-score features, PPF votes, candidate count/rank, whether a candidate has a refined pose, chosen stage. Forbidden: `mssd`, `error`, `translation`, `hit`, `oracle`, `possible`, `regret`, `category`, `visible`/`visib_fract`, `valid`/`valid_fraction`, and anything derived from GT pose. `visible` and `valid` may be used **only for after-the-fact subgroup reporting**, never for thresholding or ranking.
- **No-output (`rank` empty)**: cannot be accepted for any threshold; stays in the total denominator. For secondary ranking curves only, it gets confidence −∞ and is sorted last; its label is still failure (`Y=0`), and it is never used to fill missing confidence.

### 1.1 Experiment B residual set: complete exclusion (must reproduce)

Start from all **6,900 annotated** visible-mask instances. **First** apply `visib_fract >= 0.1` → **6,666** eligible instances (21 have no visible pixels and a further 213 are below 0.1). Key format: `SS_IIII_JJ` where `S` is zero-padded scene id, `I` is zero-padded image id, `J` is the 0-based index in `scene_gt[image]` (same as `mask_visib` index). Then, from the 6,666, remove the union of:

1. **Main reliability / research2 base panels (6,390 union):**
   - `ppf_icp/results/reliability/splits.json` → `dev`, `test`, `debug`
   - `ppf_icp/results/reliability/study/confirm/splits.json` → `test`
   - `ppf_icp/results/reliability/study/holdout/splits.json` → `test`
   - `research2/evidence.zip` → `cache/fresh/splits.json` (`test`, 205) and `cache/expand/splits.json` (`test`, 4,901)
2. **Early CAD PPF screen / history replay (50 keys):** `ppf_icp/results/obj2_cad_icp_screen/scene1_coarser_ppf.json` → `frames[i]` mapped by `(scene_id, image_id, mask_index)`; this set equals `measurements.zip` → `history/instances.json` (verified equal).
3. **Kanghan Imp2D3D 100 keys:** `team/tless-ppf-imp2d3d/results/tless_ppf_icp_eval.json` (in `final/integrate-report`/ `origin/yiliawang/tless-ppf-icp`) → records `(scene, frame, inst)`.
4. **Xuzhenpeng diagnostics:** primary (`artifacts/selection/primary_cases.csv`, 600) and replication (`artifacts/selection/replication_cases.csv`, 600), mapping `(scene_id, im_id, gt_id)`.
5. **`xiyuxsh` controlled initialization:** `icp-initialization/sample/manifest.csv` (36; `(scene, frame, instance)`); it has 0 overlap with the residual pool.
6. **`xiyuxsh` manifest count is 36, union excluded**; `Xuzhenpeng artifacts/selection/eligibility.csv` exists for all 6,900 but is only a qualification audit, **not** an experiment-use record; do not exclude all entries.

The arithmetic in order is: **6,666 − 6,390 (base) = 276; 276 − 24 (history) = 252; − 16 (Imp2D3D) = 236; − 35 (Xuzhenpeng primary) = 201; − 43 (replication) = 158; − 0 (init) = 158**. 
Fingerprint: sort the 158 keys ascending (ASCII), append a LF after each key, SHA-256 over the concatenation:
`bc931cbc0e711ded1f2230a5ced82b55ef2ff5922dbf3d8e29b8f03aa0590ea5`.
Counts: scenes 1/2/3 = 76/12/70; 83 distinct images; objects 29(31),30(30),11(21),8(20),12(18),25(15),5(8),6(6),7(6),18(3); high (`>=.85`) 132, mid 17, low 9. **This is not a new-scene holdout**: 134/158 share an image with dev; all 83 images have prior experimental use; 29/30 were in later holdout/expand. We will call it **“residual-instance supplementary check”**, not “fresh/independent”.

## 2. Experiment A (main): frozen-threshold selective prediction on the 6,085 cached panel

### 2.1 Fixed threshold

- τ* = **median of the final-only confidence scores of the 99 dev C outputs** (100 dev instances, 99 outputs, 1 no-output). We computed τ* = `0.8232011479415311` from the dev cache using only features and weights; no evaluation-set labels were consulted for this choice. Rounding for display only; apply full `float64` value. 
- Acceptance rule: `A_i(τ*) = 1{output_i exists and c_i >= τ*}`. Ties at threshold are accepted (≥). No output is always rejected. **No threshold re-tuning on evaluation panels.**

### 2.2 Quantities (all N=6,085 in the total denominator)

- `Y_i = 1{MSSD_i < 0.1*d_i}` for instances with output (for no-output Y=0 by definition in coverage risk: it is an error if considered accepted, but it can never be accepted).
- Coverage = ΣA_i / 6,085. Separately `output_conditioned_coverage = ΣA_i / 5,964`.
- Risk = Σ A_i(1−Y_i) / Σ A_i; NA if ΣA_i=0. Report also counts per 100 requests: correct accepted, wrong accepted, rejected; and precision (1−risk).
- **Primary comparator (corrected after review): same-scene, same-accept-count random acceptance AMONG INSTANCES WITH OUTPUT.** Let `O_s` be the number of outputs in scene s, `C_s` the number of successful outputs in scene s, and `A_s` the number accepted by τ* in scene s. For each scene, sample A_s of the O_s outputs uniformly without replacement. The expected number of correct accepted outputs is `Σ_s A_s C_s/O_s`, and

  `R_random^out = 1 − (Σ_s A_s C_s/O_s) / Σ_s A_s`  (sum over scenes with O_s>0; if ΣA_s=0 risk is NA).

  Define the primary effect as **ΔR = R_random^out − R_observed** (positive means the score beats same-scene random acceptance of the same number of outputs). This isolates within-scene confidence discrimination from the ability to always reject no-output.
- **Secondary system-level reference (not evidence for the score's discrimination):** the same random calculation over all `N_s` instances, including no-output: `R_random^all = 1 − (Σ_s A_s C_s/N_s) / Σ_s A_s`, with `ΔR^all = R_random^all − R_observed`. Report it separately. The previous bug was using this all-request baseline as the primary comparator; it may show a gain simply because the policy never accepts the 121 no-output cases.
- **Monte Carlo p (primary, output-conditioned):** for each of 20,000 draws, independently choose A_s outputs uniformly without replacement from O_s in each scene (seed 20261222, `numpy.random.default_rng`), compute random accepted-error count; one-sided p = (1 + #{draw error rate ≤ observed})/(1+draws). Report the analogous all-request p only as secondary. This is descriptive; no multiple-testing claim.

### 2.3 Uncertainties, scenes, sensitivity

- Main interval: **17-scene cluster bootstrap**, 10,000 paired resamples (seed 20261222) for (observed risk, ΔR primary, coverage); percentiles 2.5/97.5. We explicitly state it describes these 17 scenes, not a superpopulation. **If a bootstrap draw has zero total acceptances, its risk and ΔR are NA; report the number of such invalid draws.** 
- **Zero-acceptance scenes:** a scene with `A_s=0` has `risk_s=NA`; it is **not** counted as improved. **“Majority of scenes improve” is pre-defined as at least 9 of the 17 scenes with `ΔR_s^out = R_random_s^out − R_obs_s > 0`**; zero-acceptance scenes are not counted.
- **Leave-one-scene-out** range for observed risk, primary ΔR, and coverage. Report per-scene coverage and risk at τ*, including the worst risk scene. Scene-equal and object-equal mean risks include only groups where risk is defined, and we report the number of valid groups (and exclusions). 
- **Subgroups (descriptive only):** visibility bands from GT metadata: <0.5, 0.5–<0.85, ≥0.85; by object; report n, accepted, risk. These fields are not inputs to confidence.
- Predictor of record: final selected joint score. **If observed risk is lower than the primary output-conditioned random baseline, the scene-bootstrap 95% interval for ΔR lies above 0, and at least 9/17 scenes have ΔR_s^out>0, we may say the final score has value for cross-scene acceptance decisions on these scenes.** If not, or if intervals include 0, report descriptively and do not claim robust transfer. No binary "success" is required; all outcomes are useful.

### 2.4 Secondary confidence signals (all pre-specified; exploratory comparisons)

All from cached candidate records, without fitting or using truth:
1. **Initial best** = maximum joint score of initial candidates (all up to 20).
2. **Initial margin** = top initial score − second-highest initial score; defined only if ≥2 initial candidates; otherwise missing (−∞) and not used for that instance.
3. **Final margin** = (max over top-5 kept candidates of max(pre score, robust score)) − second-highest of those same five per-candidate maxima; defined only if ≥2 kept candidates; otherwise missing.
4. **Rule agreement** (extra signal; computed from cached outcomes): 1 if the fixed `votes` Top-5 arm and score Top-5 arm choose the same `(original PPF rank, stage)`, else 0; if no output in either rule, missing; exploratory only, not "free" confidence for the primary single-pipeline output.
For each signal: AUROC for Y over all 6,085, where a missing signal is assigned −∞ and sorts last. **Assigning −∞ to a missing signal does NOT change its true label Y** — a successful output with a missing margin remains a positive; ties use average ranks. AURC is computed only on the subset of defined-signal outputs `M = n_defined`, sorted descending by confidence, ties by key ascending; `AURC=(1/M)Σ_{k=1..M} risk@k`; lower is better. **Fixed-coverage** points use `k=floor(q*N)` with `N=6,085` for q=25/50/75%; if fewer than k instances have a defined signal, report **NA** — never fill with no-output. Missing/no-output may be accepted only in the ranking sense, never by the frozen threshold. Report `n_defined`. **Fixed-coverage and AURC numbers are ranking-only, not a deployable threshold.**
**Threshold tie handling:** accept all scores exactly ≥τ. For fixed-coverage sorting: deterministic `(−confidence, key)`. For AUROC: average ranks for ties. No imputation except the pre-specified −∞ for missing/no-output.
- We also report a **reliability/calibration table** (score decile × n × empirical success), explicitly noting that the uncalibrated joint score is not a probability.

## 3. Experiment B: 158 residual-instance supplementary check

- Use exactly the 158 list and SHA above. No evaluation results seen before protocol commit for these 158 in the new runner. 
- **Same candidate pool for both arms**: for each instance, one PPF match (using `Predictor` internals: same `PPF3DDetector(0.075,0.05,30)`, same `sample_surface` seed/parameters, same scene sampling `s2r5vox` via `points`, same normals), max 20 initial candidates; evaluate all initial features once. `score` arm takes Top-5 by initial joint score; `votes` arm takes Top-5 in PPF vote order. Both refine their (possibly different) 5 candidates with the same `refine_visible(..., mode='robust')` using 4,000 model points; final choice over post + pre uses `max(score)` with post first then earlier candidate on ties. Keep the `Predictor.predict` semantics exactly.
- **Primary B outcomes:** paired 2×2 counts (score-only correct, votes-only correct, both correct, both wrong), net success difference (score−votes; instances; pp), plus per-scene (1/2/3), per-object (10) tables, scene-equal and object-equal averages, leave-one-scene-out. Report exact McNemar **reference only** ignoring clustering. For uncertainty we will use an **image-cluster bootstrap stratified within each of the 3 fixed scenes** (resample images with replacement within a scene, 10,000 reps, seed 20261222) only as a descriptive interval for these scenes. Do not pool 158 with the 6,085 for significance.
- **Frozen confidence transfer:** apply the same τ* =0.8232011479415311 (never recalibrate) to the score arm's final scores on 158; report accepted count, coverage (N=158 and outputs only), risk, and the **output-conditioned** same-scene random expected risk (`R_random^out` using O_s outputs; primary definition as in A). Report the all-request baseline only as secondary. No threshold search; no claim about a new threshold.
- Secondary descriptive: runtime per arm (PPF match once; feature/refine/score times separately), number of candidates, chosen rank/stage, output counts, per-scene direction. 
- **If score does not beat votes on these 158, that is a valid result**: report inconclusive/does not support extension; retain the historical 6,085 result with its scope. Do not re-select hypotheses or tune on 158.
- Minimum validation before running: after implementing shared runner, compare it to existing `Predictor.predict` on at least 8 residual cases spanning ≥4 objects (both score/votes arms): ranks and scores must match (`abs(score diff)<1e-9`, same chosen pose index/stage); if not, stop and fix the runner before evaluation. 
- Truly new-domain / predicted-mask test is **out of scope** (we do not claim to have removed GT masks). No experiment C is included in this protocol.

## 4. Ground-truth leakage and verification plan

1. **Replay equality before evaluation:** reconstruct C outcomes and final scores for all 6,085 + dev; compare every case's chosen `rank`, `stage`, `mssd`, `hit` to the archived `run/progress/{panel}/outcomes.csv` C row. Require exact match (same count 3,697 hits; 5,710 post + 254 pre + 121 empty). Also verify dev 99 outputs, τ*, hit count 52. If any mismatch, abort.
2. **No-leak unit test:** take random synthetic records and the actual feature arrays; replace all label-derived fields (`hit`,`mssd`,`error`,`translation`,`oracle`,`possible`,`regret`,`category`,`visible`,`valid`) with shuffled/constant/None values; call all confidence/acceptance functions; **candidate selection, confidence scores, sort order, acceptance masks and all decision denominators must be identical.** The evaluation labels `y_true` will of course change when labels are shuffled, so we do not require AUROC inputs/values to stay the same; we require only that the decision functions never read label fields. Only after predictions/decisions are frozen may label fields be joined for evaluation.
3. **Formula tests:** synthetic cases for coverage/risk with no-output (must stay in total denominator, cannot be accepted), threshold ties (≥), no accepted → risk NA, primary random baseline expected correct accepted = Σ_s A_s C_s/O_s (output-conditioned), secondary all-request = Σ_s A_s C_s/N_s, zero-accept scenes → risk NA and not counted as improved, invalid bootstrap draws → NA. 
4. **Deterministic seeds and code snapshot:** all random seeds fixed (20261222). Save git commit, Python/numpy versions, input archive hashes, `protocol.md` hash, and command lines in `manifest/` and `eval/`.
5. **Time record:** after approval, commit protocol and manifests to branch `research/pose-trust`, tag `pose-trust-protocol-v1`, and push the branch to origin before running any evaluation; commit timestamp + hash is the pre-evaluation record. Any protocol change must be a new commit before viewing corresponding result (log in `PROTOCOL_CHANGES.md`). We note prior aggregate numbers (C hits 3,697/6,085 etc.) were already known from existing reports before this protocol; therefore this is a pre-specified reanalysis, not a blinded new experiment.

## 5. Exact deliverable structure (only additions)

```
research/pose_trust/
  README.md
  protocol.md
  PROTOCOL_CHANGES.md
  manifest/{sources.json,exclusions.csv,residual_158.csv,SHA256SUMS.txt}
  audit_splits.py
  replay_cache.py
  confidence.py
  evaluate_risk.py
  run_residual.py
  tests/test_manifest.py
  tests/test_confidence.py
  tests/test_no_leak.py
  tests/test_replay.py
  eval/{panel_C_scores.csv, risk_primary.json, risk_signals.csv, residual_158_results.csv, ...}
  figures/{risk_coverage.png, per_scene.png, reliability.png, residual_paired.png}
  REPORT.md
```

## 6. Stopping / reporting rules

- Report all pre-specified outcomes, including null/negative. Main claims distinguish: A = pre-specified reanalysis (not fresh confirmation); B = residual same-dev-scenes supplementary; no GT-mask removal, no external dataset, no official BOP leaderboard result.
- The frozen threshold is a research working point from the dev median, not a robot safety tolerance. No claim "calibrated probability" or "robot-safe".
- If A shows weak/unstable transfer: conclusion is "joint score has candidate-ranking value but not yet an instance-level reliability guarantee." This is a valid, publishable negative result.
- If B score ≤ votes: report it as non-replication on residual sample, do not merge panels to restore significance.

## 7. Interpretation grid (pre-committed)

| Result | Allowed conclusion |
|---|---|
| τ* reduces accepted risk vs the primary same-scene random baseline among **outputs**, 95% scene CI for ΔR above 0, and at least 9/17 scenes with ΔR_s>0 (zero-accept scenes not counted) | final score has cross-scene accept/reject decision value (on these scenes) |
| AUROC good, threshold unstable across scenes | ranking ability but absolute threshold transfer insufficient |
| overall risk reduction but the primary output-conditioned random baseline comparison is not better | 未证明存在同场景内的置信筛选收益；表观改善可能受场景构成（以及自动拒绝无输出）影响 |
| high-vis useful, low-vis has high-confidence errors | scope boundary |
| 158 score ≤ votes | supplementary check does not support extension; keep historical 6,085 result with its scope |
| all confidence signals near random | joint score good for candidate ranking, insufficient as instance-level reliability |
