# Pose-Trust III｜Oracle-box-prompted MobileSAM mask transfer with known object identity

Phase I/II 之后的第一步“真实分割模型预测 mask”实验。**明确边界**：在 **GT 指定目标实例、已知物体身份、GT 可见区域紧致 bbox** 的条件下，用 MobileSAM 从 RGB 生成预测掩码；是 **oracle-box-prompted**，不是完全去 GT / 自动检测 / 独立验证。

- 协议：v1.1，Codex v1.0 REVISE → v1.1 APPROVE；文件 `protocol.md`，SHA256 `bc70f930…54e93e`；预注册 commit `7ac33fd`（tag `pose-trust-iii-protocol-v1`）。
- 模型：`mobile_sam.pt` SHA256 `6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f`；下载 URL 见 `manifest/sources.json`；本机权重路径 `../weights/mobile_sam.pt`（repo 外）。
- 数据：固定 480 test 实例、12 场景 4–15、334 图、20 物体；GT `mask_visib` 只用于生成 prompt bbox 和 mask 质量评估，GT `scene_gt` 只在选定候选后读取。GT mask 像素不进入预测臂的 Predictor。

## 复现（先读协议）

> **在隔离的、尚无结果文件的工作区/临时 worktree 完整重跑。** 现有结果目录已有 `pred_masks/` 和 CSV：`segment_masks.py` 会先覆盖掩码，随后 `run_predmask.py` 因输出 CSV 已存在而拒绝覆盖，可能混用新旧产物。先 `git worktree add /tmp/pose3-repro research/pose-trust-iii`（或复制到新目录），在干净目录从头跑。

```bash
cd "$HOME/Documents/ChatGPT/boston robot"
# 1) mask generation: root .venv (torch/ultralytics), CPU, 480 masks
.venv/bin/python research/pose_trust_iii/segment_masks.py
# 2) GT control validation arm (~480 predictions) and predicted-mask arm
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
 ppf_icp/.venv/bin/python research/pose_trust_iii/run_predmask.py --source gt --workers 6
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
 ppf_icp/.venv/bin/python research/pose_trust_iii/run_predmask.py --source pred --workers 6
# 3) hard validation; any failure -> stop
ppf_icp/.venv/bin/python research/pose_trust_iii/validate_predmask.py
# 4) metrics + paired key-aligned 12-scene bootstrap
ppf_icp/.venv/bin/python research/pose_trust_iii/evaluate_predmask.py
ppf_icp/.venv/bin/python research/pose_trust_iii/make_figures_iii.py
```

**Hard validation:** GT control must equal Phase II `research/pose_trust_ii/eval/clean_predictor_scores.csv` (same keys/scene/object; same selected/rank/stage/hit; score<1e−9, MSSD<1e−6; no-output fields exact). Any mismatch fails; do not adjust. Mask quality: all 480 masks saved; missing/empty are distinct; no GT fallback.

**Fixed model rules:** BGR image via cv2; inclusive GT-visible-mask bbox, no padding; MobileSAM CPU FP32, `imgsz=1024`, `conf=0.25` strict internal quality filter, `multimask_output=False`, `mask_threshold=0.0` (Ultralytics defaults); returned bool mask shape must equal 720×540; no interpolation/morphology. Pre-protocol 5-image API smoke check: keys 09_0064_02, 05_0468_00, 09_0304_00, 07_0486_00, 09_0319_02; IoU approx .880/.912/.894/.640/.605; no tuning used.

**Statistics:** frozen τ*=0.8232011479415311; acceptance `output && score>=τ*`; no-output is hit=0/accepted=0, −∞ only for all-480 AUROC. 12-scene paired cluster bootstrap: 10,000, seed 20261222, same draws both arms, variable N_b, wrongPer480=480W/N_b, ΔhitsPer480=480(ΔH)/N_b; valid/invalid counts reported. Descriptive only; no formal significance/equivalence claims.

**Not claimed:** GT-free, detector, arbitrary segmenter robustness, independent validation, SOTA, safety guarantee. Predicted-mask experiments are still oracle-prompted; automatic detection is Phase IV. See [REPORT.md](REPORT.md) and [REVIEW.md](REVIEW.md).
