# Pose-Trust III protocol v1.1 — Oracle-box-prompted MobileSAM mask transfer with known object identity

**Status:** post-hoc follow-up after Pose-Trust I/II; submitted for pre-run approval. Same T-LESS test 480 and labels already examined; **exploratory, not independent validation**.
**Baseline:** `research/pose-trust-ii` at `b077d356ef9b5d3c5a1757c1293110b820caac53`; main `bcb7f67`. Old branches/tags untouched. After approval create `research/pose-trust-iii`, add only `research/pose_trust_iii/`, commit/tag/push protocol+manifest+code **before** running.

## 0. Exact scope and oracle disclosure (read first)

Question: keeping the Phase I/II C pose pipeline and frozen accept rule fixed, how do masks produced by a **real segmentation model** change risk–coverage when the GT pixel mask is no longer supplied?

**Setting:** in `GT 指定目标实例、已知物体身份、GT 可见区域紧致边界框` 的条件下，用 **MobileSAM** 从 RGB 图像生成预测掩码。This is **Oracle-box-prompted MobileSAM mask transfer with known object identity**. It is **not** a full de-GT / automatic segmentation front-end, not an object detector, and not a real-deployment claim. The GT visible bbox contains precise visible-extent information; a real detector's box definition, misses, and instance association can differ. We use this exact name in titles/abstract/results; never call it “GT-free” or “perfect detector box”.
- Model: `mobile_sam.pt` SHA-256 `6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f`, from `https://github.com/ultralytics/assets/releases/download/v8.4.0/mobile_sam.pt`; root `.venv` Python 3.13.15, PyTorch 2.15.0, torchvision 0.29.2, Ultralytics 8.4.216, OpenCV 4.14.0, NumPy 2.5.5, CPU, FP32; pose env `ppf_icp/.venv` Python 3.12.14, OpenCV 4.14.0, Open3D 0.19.0, NumPy 2.5.5.
- Data: same fixed 480 test instances (`ppf_icp/results/reliability/splits.json["test"]`; SHA `ad9c3f2b…`): 480 unique keys, 12 scenes 4–15, 20 objects; data root `ppf_icp/data/tless`; 334 distinct RGB images. RGB image used by segmenter; GT `mask_visib` only for prompt bbox and mask-quality scoring; `scene_gt` pose only **after** the chosen pose/score is fixed. No GT-mask pixel is passed to the pose pipeline.
- **Smoke disclosure:** before protocol, 5 images viewed only to check API/runtime with MobileSAM: first five split keys `09_0064_02, 05_0468_00, 09_0304_00, 07_0486_00, 09_0319_02`; observed mask IoU vs GT ≈ 0.880, 0.912, 0.894, 0.640, 0.605 and runtime ≈ 0.26–0.35s each; all 5 are within formal split. No model/parameter selection based on formal outcomes.
- Not claimed: GT-free, automatic detection, new data, robustness to arbitrary segmenters/detectors, official BOP, SOTA, robot safety.

## 1. Mask generation — frozen inference/post-processing (root `.venv`, CPU)

For each of the 480 instances `(scene,image,index)`:
1. `cv2.imread` `test_primesense/{scene:06}/rgb/{image:06}.png` → BGR ndarray (do not pre-convert; Ultralytics converts BGR→RGB internally). Prompt bbox = inclusive `[xmin,ymin,xmax,ymax]` of GT `mask_visib>0` pixels, one box, **no padding**. Read GT mask for this box only.
2. Call Ultralytics `SAM(...)` with **CPU, FP32, `imgsz=1024`, single box, `multimask_output=False`, `conf=0.25`** (Ultralytics SAM default quality filter uses strict `pred_scores > 0.25`), `mask_threshold=0.0` (model default), `verbose=False`. Output mask shape must equal image (720×540); no own interpolation/morphology. Freeze these settings; no post-hoc changes.
3. Distinguish cases exactly: `masks is None` or zero-length mask tensor → `mask_missing=1`, use all-zero mask; one returned all-zero mask → `mask_missing=0, mask_empty=1`; read error/inference exception/multiple masks/wrong shape → record error & stop, never disguise as normal empty.
4. **Must save all 480 lossless predicted masks** (e.g. PNG 0/255) under `eval/pred_masks/`, including all-zero masks; compute per-file SHA-256. `eval/mask_quality.csv`: key, scene, object, prompt bbox, pred_area, gt_area, mask_iou, mask_recall=inter/gt_area, mask_precision=inter/pred_area, area_ratio=pred_area/gt_area (by instance, then summarize), mask_empty, mask_missing, mask_path, mask_sha256, seconds. Pred area=0 ⇒ recall=precision=iou=0, area_ratio=0 (GT visible masks are non-empty for all 480).
5. No tuning of bbox padding, mask threshold, model size etc after outcomes; no fallback to GT mask for empty/bad predicted masks. All 480 remain in denominators.

## 2. Pose pipeline, hard controls, leakage

- **Prediction arm:** use `predict.observation(r["s"], r["i"], mask_file=predicted_path)` → depth (scaled), predicted bool mask, K; do **not** use `frame()` before selection. `Predictor(o).predict(depth, predicted_mask, K, mode="robust", top=5, rule="score")`; original Predictor precision only (weights 0.6/0.2/0.1/0.1). After chosen candidate/score fixed, use `frame(r)` to obtain GT pose and compute MSSD (`metric(pose,gt)`), hit=int(MSSD<0.1*diameter). No-output branch = no choice, `n_ppf=0, selected=[], hit=0, accepted=0, rank/stage/score/MSSD empty`.
- **GT control arm:** same new runner with `observation(..., index=j)` (GT mask) for 480; compare to Phase II `eval/clean_predictor_scores.csv` SHA `1ac96f8b…` (original precision). Hard checks: exact same 480 unique keys, scenes/objects match; if both outputs: selected/rank/stage/hit/acceptance exact, score/MSSD finite within |Δscore|<1e-9, |ΔMSSD|<1e-6; if both no-output: n_ppf=0, selected=[], rank/stage/score/MSSD empty, hit=0; any single-side output, missing/duplicate key, scene/object mismatch → fail & stop. **Check `isfinite` before subtraction/comparison**, never let NaN comparison pass. Save failure log.
- **Prediction leakage tests must execute, not mock-only:** verify predictor selection code receives only depth, predicted mask, K, weights; `observation` only; GT mask/bbox/pose not passed to Predictor; GT pose read only after choice. Run with mocked/checked inputs to assert. Keep deterministic.
- **Frozen τ* = 0.8232011479415311 unchanged** from Phase I; no retuning. Original precision for both arms; do not mix Phase II stress precision.

## 3. Outcomes and statistical definitions (pre-specified)

**Mask quality (480):** mean/median/min/max mask IoU; mean/median recall/precision/area_ratio; counts IoU<0.5, 0.5–<0.75, 0.75–<0.9, ≥0.9; empty/missing counts; mean seconds. No dropping.

**Frozen acceptance (480 requests):** acceptance = `output && score>=τ*` (ties accepted). No-output ⇒ hit=0, accepted=0; only full-480 AUROC assigns −∞ to no-output. A=accepted, C=correct accepted, W=A−C, coverage=A/480, risk=W/A (NA if A=0), output-conditioned coverage=A/N_output (NA if no outputs), precision=C/A (NA), AUROC(all 480 no-output=−∞, average ranks), AUROC(outputs only; NA if one class), wrong per 480=480*W/480=W, overall hits (all 480; hit can be 1 even if not accepted), outputs. Same definitions Phase I/II.
- **Paired GT→pred masks**: for every instance, state = (accepted correct, accepted wrong, rejected); report 3×3 transition table GT-state→pred-state. Also paired hit 2×2 table and counts of clean-hit lost / new hit. Descriptive.
- **Paired contrasts vs Phase II GT clean baseline** (same 480, original precision): Δrisk_pp=100(risk_pred−risk_GT), Δcoverage_pp=100(coverage_pred−coverage_GT), ΔAUROC_all, Δwrong_per480, Δhits (actual count difference). Report point estimates.
- **Paired 12-scene cluster bootstrap (mandatory):** 10,000 draws, seed 20261222, `np.random.default_rng(20261222)`; each draw samples 12 scenes with replacement, retains all rows of selected scenes with multiplicities; same scene draws for both arms. Let actual requests in draw = N_b. Then coverage_b=A_b/N_b; risk_b=W_b/A_b; wrongPer480_b=480*W_b/N_b; ΔhitsPer480_b=480*(H_pred,b−H_GT,b)/N_b (original-sample Δhits is actual count difference). **Per-arm key→row maps built independently; never rely on CSV order.** Contrasts use only draws where both arms' metric valid. Report valid & invalid counts for every metric, percentiles, NA if all invalid. No formal significance/multiplicity; descriptive. Single-arm shuffle, unequal cluster sizes, duplicate selected scene, zero-accept tests required.
- **AUROC caveat:** hit labels and output-able sets can change between arms; ΔAUROC is not purely a ranking-ability change; report it as descriptive with this caveat.

## 4. Interpretation / prohibited claims

- If risk/coverage similar, state only descriptive behavior on this 480 subset with oracle-box MobileSAM masks, known identity and GT instance; do not claim statistical equivalence/non-inferiority, GT-free, automatic detection, independent validation, robustness to arbitrary segmenters/detectors, SOTA, deployment safety.
- If degraded, report as boundary; report all 480, no cherry-picking/any mask/model/threshold/α posthoc. No formal significance tests; bootstrap descriptive only.
- No-GT-prompt automatic detection is Phase IV (requires object discovery, instance matching, false positives; not approximated by GT-IoU mask selection here).

## 5. Reproducibility / deliverables

```
research/pose_trust_iii/
  protocol.md README.md PROTOCOL_CHANGES.md REVIEW.md
  manifest/{sources.json,SHA256SUMS.txt}
  segment_masks.py            # root .venv: RGB + oracle bbox -> masks + mask_quality.csv
  run_predmask.py             # ppf_icp/.venv: pred/GT mask -> Predictor scores (hard GT control)
  validate_predmask.py        # GT control vs Phase II clean; all-key/shape/finite checks
  evaluate_predmask.py        # frozen tau metrics + paired key-aligned scene bootstrap
  make_figures_iii.py
  tests/
  eval/{mask_quality.csv,pred_masks/,gt_control_scores.csv,predmask_C_scores.csv,
        predmask_summary.csv,predmask_contrasts.csv,predmask_bootstrap_summary.csv,
        predmask_results.json,predmask_validation.json,run_metadata.json}
  figures/{mask_iou.png,predmask_risk_coverage.png}
  REPORT.md
```
Record actual model path/full hash, both Python envs, thread settings, input manifest digest, per-instance bbox. Pre-run protocol commit/tag/push before running; results commit/tag/push after independent audit; do not modify old branches/main.
