# Pose-Trust II｜风险目标阈值校准 + 掩码/深度压力迁移

Phase I（`research/pose-trust@d821575`）的后续，**post-hoc、探索性**：数据已用于 Phase I，不是独立验证。完整协议见 [protocol.md](protocol.md)（Codex 两轮审稿：v1.0 REVISE → v1.1 APPROVE；见 [APPROVAL.md](APPROVAL.md)）。

## 两个问题

- **C. Cross-fitted empirical risk targeting（不重跑推理）**：用 17 折 leave-one-scene-out，在另 16 个场景上选阈值使训练经验风险≤α（α∈{5,10,15,20}%，整数约束 `100W<=kA`），在留出场景评估。报告 pooled risk/coverage、逐场景、阈值分布、fallback 数；**不是**分布无关/conformal 保证。只使用 `panel_C_scores.csv` 中非 dev 的 6,085 条。
- **D. Mask/depth-stress transfer（新增推理）**：在主测试 480 个实例上，用 `stress.perturb` 的 clean/erode2/dilate2/right3/drop30 五种条件重跑 C 臂（初始综合分 Top5 → robust ICP），保存此前缺失的最终 **score**；应用**不变**的 τ*=0.8232011479415311，报告 accepted/risk/coverage/AUROC、每 480 错误放行及相对 clean 差；12 场景配对 bootstrap 10,000 次（seed 20261222）。
- **精度冲突规定**：D 主实验统一用原 stress 精度（float32 场景法向量）并严格复核旧 `preselection_decisions.csv` 的全部 2,400 条 selected/rank/stage/hit/mssd；另跑 480 条 **Predictor 原精度 clean** 与 Phase I `panel_C_scores.csv` test 比对（score<1e−9）；两种精度的差异单独报告，不混用。

## 复现

前置：local T-LESS data、`ppf_icp/results/reliability/measurements.zip`、`evidence.zip`、Phase I outputs（均在原项目），以及 `ppf_icp/.venv`。

```bash
cd "$HOME/Documents/ChatGPT/boston robot"
# 1) 不重跑推理的 calibration
ppf_icp/.venv/bin/python research/pose_trust_ii/evaluate_calibration.py
# 2) D main stress: 5*480（约需预留 60-90min serial；可 4 workers 并行，不保证门限）
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
 ppf_icp/.venv/bin/python research/pose_trust_ii/run_stress_c.py --mode stress --workers 4
# 3) 独立 clean Predictor 原精度校验 480
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
 ppf_icp/.venv/bin/python research/pose_trust_ii/run_stress_c.py --mode predictor-clean --workers 4
# 4) 硬校验 + 跨精度报告；任何硬失败即停
ppf_icp/.venv/bin/python research/pose_trust_ii/validate_stress.py
# 5) D 指标 + 12 场景配对 bootstrap
ppf_icp/.venv/bin/python research/pose_trust_ii/evaluate_stress.py
ppf_icp/.venv/bin/python research/pose_trust_ii/make_figures_ii.py
```

**已有 CSV 时重跑**：`run_stress_c.py` 会拒绝覆盖现有输出；复现时请指定新的 `--out`（例如 `eval/rerun_158/stress_C_scores.csv`），或在独立 worktree 中运行，不要覆盖 `eval/` 的正式结果。`evaluate_stress.py` 从 `eval/stress_C_scores.csv` 读取。

**硬验证失败即停**：不放宽容差、不评价、不重挑阈值。同精度不一致（stress重跑 vs 旧 preselection_decisions；Predictor clean vs PhaseI test）触发 `validate_stress.py` exit 1。跨精度差异只报告。

## 文件

| 文件 | 作用 |
|---|---|
| `protocol.md` | v1.1 冻结协议（含精度规则、C 风险约束/零接受、D 验证/排序规则、禁止声明） |
| `make_manifest.py` | 输入哈希、T-LESS 清单摘要、环境记录（`manifest/sources.json`） |
| `evaluate_calibration.py` | C：17 折 cross-fit、integer risk constraint、逐场景 threshold/train/wrong、control |
| `run_stress_c.py` | D：C 臂 stress 压力运行（--mode stress）和 Predictor 原精度 clean 校验（--mode predictor-clean） |
| `validate_stress.py` | D 的 2,400+480 硬验证；跨精度对比 |
| `evaluate_stress.py` | D 的 frozen-τ risk/coverage/AUROC、fixed coverage、paired scene bootstrap、contrasts |
| `make_figures_ii.py` | calibration / stress risk–coverage / per-scene 图 |
| `tests/` | 整数风险边界、ties、fallback、fold 泄漏、stress 指标/自助法 smoke tests |
| `eval/` | 结果 CSV/JSON/JSONL |
| `REPORT.md` | 最终结果、限制与下次工作 |

## 事前已声明的边界

- Phase II 的数据已在 Phase I 看过；这是 **exploratory, not independent validation**。不能声称分布无关/conformal/机器人安全保证、不能把 17 个不同阈值当一个部署阈值、AUROC 不是 calibrated probability、人工 GT mask 扰动不是真实预测分割鲁棒性、一个 drop30 种子不代表所有缺深度分布。
- C 无正式显著性检验（数据已看过、训练折重合、阈值自适应、α 多点）；只报告全部计数、`100(R_pooled−α)` pp、worst/over-target 场景。
- D 报告全部 5 个条件，不适者不删、不早停（除硬校验失败）。
- 所有文件/标签/复现 hash 见 `manifest/sources.json` 与 `manifest/SHA256SUMS.txt`（预注册快照）。
