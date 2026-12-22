# Pose-Trust II — 交叉拟合风险目标阈值与掩码/深度压力迁移

**状态**：post-hoc 探索性 follow-up（2026-12-22），**不是独立验证**；数据已在 Phase I 看过。协议 v1.1 经 Codex 两轮审稿（v1.0 REVISE → v1.1 APPROVE），预注册于 `research/pose-trust-ii` 的 commit `135bd5e`（tag `pose-trust-ii-protocol-v1`），之后才运行 C/D。Phase I 的 `research/pose-trust@d821575`、标签、结果和 main 均未改动。数值与协议合规性由独立子代理复核，审计问题修正后 **AUDIT_PASS**；Codex 结果后审计（额度恢复后重试）为 **FINAL_REVIEW_PASS**，其 1 条非阻断的单位修正已应用到附属 bootstrap 表（主结果不变；详见 [REVIEW.md](REVIEW.md)）。

**一句话结果**：在 6,085 条历史 C 请求上，用其他场景选“达到目标风险”的阈值**不提供风险保证**——四个目标 α=5/10/15/20% 的 pooled held-out 风险为 **6.80/10.22/15.26/20.39%**，全部略高于目标；但覆盖率为 **12.1/52.9/65.7/73.8%**，比固定 τ\*（38.82% coverage、7.03% risk）在 α≥10% 时覆盖更多而风险也更高。在 480 个主测试实例的 GT mask/深度人工扰动上，冻结 τ\* 的**风险点估计未升高（所有 Δrisk 的 95%CI 跨 0）**：clean 15.17%，四个 stress 条件 12.40–14.63%，但 dilate2/right3 的覆盖明显下降；AUROC 仍约 0.899–0.919。

---

## 0. 边界（先读）

- 本页统计是对 Phase I 已用数据的**后续探索**；阈值选法是在看完 Phase I 结果后提出，虽在运行前预注册，但不能叫独立外部验证，也不改变 Phase I 主结论。
- C 是 **cross-fitted empirical risk targeting**，不是 distribution-free / conformal guarantee；“在 16 场景上经验风险≤α”不意味着新场景也≤α；17 个阈值不是已部署的单一全局阈值。
- D 是 **GT mask/深度的人工扰动**，不是预测分割器、不是去 GT mask；drop30 只是一个固定种子；480 只是主测试子集，不是新样本。
- 没有官方 BOP、没有机器人/抓取验证；AUROC 不是 calibrated probability。Phase I 的 object 26/18、worst-scene 和 B residual 风险仍成立，见 `../pose_trust/REPORT.md`。

---

## 1. Experiment C — 交叉拟合经验风险目标阈值（不新增推理）

**数据**：`../pose_trust/eval/panel_C_scores.csv` 实际 6,185 行，**明确排除 100 条 dev**，剩 6,085 个唯一 key、场景 4–20、5,964 输出、121 无输出、3,697 hits；dev 不进入任何折或统计。输入 SHA256 `75cec367…`。

**规则**（详见 `protocol.md`）：对每个 held-out scene s，用其他 16 个场景选一个 t_s：
- 候选 = training outputs 的每个 unique final score；按分数降序、同分整组，遍历**所有**候选；
- 约束用整数 `100*W ≤ k*A`（k=5/10/15/20，分别对应 α=5/10/15/20%），`A>0`；
- 选满足约束的**最大 A**，并列取更大 t；训练无可行解才 fallback `t=+∞`；
- 将 t_s 只应用于 held-out scene；有限 t_s 可能在 held-out 零接受；pooled 分母 6,085。

### 1.1 C 结果

| α | accepted | correct | wrong | pooled risk | coverage | risk−α | 超标场景 | 最差场景（accepted / wrong） |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 5% | 735 | 685 | 50 | **6.80%** | **12.08%** | +1.80 pp | 3/17 | scene 7：97 / 28 → **28.87%** |
| 10% | 3,219 | 2,890 | 329 | **10.22%** | **52.90%** | +0.22 pp | 6/17 | scene 7：255 / 64 → **25.10%** |
| 15% | 3,998 | 3,388 | 610 | **15.26%** | **65.70%** | +0.26 pp | 8/17 | scene 15：215 / 66 → **30.70%** |
| 20% | 4,488 | 3,573 | 915 | **20.39%** | **73.76%** | +0.39 pp | 9/17 | scene 15：224 / 75 → **33.48%** |

- 四个 α 的**训练侧**约束都恰好满足（最大 training risk = α）；但 held-out pooled risk **四个都略高于目标**，且每折阈值/覆盖不同。
- 所有 68 个 fold 均无训练 fallback；所有 17×4 个 held-out 折都有至少一个 accepted（zero-accept=0）。阈值范围：α=5% 0.847–0.883；10% 0.787–0.798；15% 0.759–0.767；20% 0.732–0.741（finite thresholds; median 0.876/0.795/0.763/0.738）。
- 与固定 τ\*=0.8232：**38.82% coverage、7.03% risk**（same 6,085，2,362 accepted / 166 wrong）。Accept-all-outputs 参照：98.01% coverage、38.01% risk。α=5% 的阈值更保守，coverage 12.1% 但 pooled risk 6.80%；α≥10% 的阈值更宽，coverage 更高但风险也超过 τ\*。**不能用本分析声称“校准后达到目标风险”**。
- 本分析**不做正式显著性检验**（相同数据已看过、17 折训练集高度重叠、阈值自适应、四个 α 多个工作点）；完整逐场景 training/held-out A/W 与阈值见 `eval/calibration_thresholds.csv`，pooled 表见 `eval/calibration_summary.csv`。

![Calibration](figures/calibration.png)

**解释**：平均意义下，用其他 16 场景选择阈值后非常接近目标（pooled excess +0.22～+1.80 pp），但“最差场景”仍然很高（25–33%），3–9 个场景超过目标。它说明**跨场景分布差异仍是主要障碍**；也说明 α=5% 并不是免费的——需要把覆盖率降到 12%。不得把 pooled≤α 或本表当作每场景保证。

---

## 2. Experiment D — C 臂在 mask/深度压力下的冻结阈值迁移

**数据/任务**：主 `results/reliability/splits.json["test"]` 的 480 个实例（12 场景）、5 个条件（clean/erode2/dilate2/right3/drop30，完全复用 `stress.perturb`）；C 臂：PPF 最多 20 候选 → 初始综合分 Top-5 → 这 5 个做 robust ICP → post/pre 取高；最终阈值仍为 **τ\*=0.8232011479415311，不重调**。

**精度核验（关键）**：旧 stress 用 float32 场景法向量，`Predictor/evaluate` 用原精度；两者已知有微小差异。因此：
1. **D 主实验**5×480 统一用旧 stress 精度。重跑的 2,400 条与旧 `preselection_decisions.csv` 的 `selected/rank/stage/hit/mssd` **全部一致**（mismatches 0；max |ΔMSSD| = 0）。
2. 另跑 480 条 **Predictor 原精度 clean**：与 Phase I `panel_C_scores.csv` test 的 selected/rank/stage/hit 全一致，**max |Δscore| = 0**、max |ΔMSSD| = 0（<1e−9 硬校验通过）。
3. 两种精度的 clean 对比：both-outputs 465 条，max |Δscore|= **3.49e−9**，mean 4.93e−11；selected 集合差=0、chosen rank/stage 差=0、τ* 接受决定差=0（`eval/clean_precision_compare.json`）。所以精度差异不改变任何决策。
4. 上述任一**同精度**硬校验失败即停；本次 `stress_validation.json`、`clean_precision_validation.json` 都为 `ok=true`。D 主实验只用 stress 同精度 clean 作对照，不混用两种精度。

### 2.1 D 结果（480 个请求；无输出自动拒绝；n=480）

| 条件 | outputs | accepted (correct/wrong) | coverage | **risk** | AUROC(all) | Δrisk (pp) [95% CI] | Δcoverage (pp) [95% CI] | wrong/480（Δ） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 465 | 145 (123/22) | 30.21% | **15.17%** | 0.899 | — | — | 22 (—) |
| erode2 | 449 | 164 (140/24) | 34.17% | 14.63% | 0.906 | −0.54 [−5.79, +4.31] | +3.96 [+1.58, +6.79] | 24 (+2) |
| dilate2 | 480 | 82 (71/11) | 17.08% | 13.41% | 0.919 | −1.76 [−6.93, +3.93] | −13.13 [−16.95, −9.35] | 11 (−11) |
| right3 | 475 | 129 (113/16) | 26.88% | 12.40% | 0.907 | −2.77 [−7.23, +1.71] | −3.33 [−5.23, −1.52] | 16 (−6) |
| drop30 | 462 | 145 (124/21) | 30.21% | 14.48% | 0.906 | −0.69 [−4.55, +3.11] | +0.00 [−1.77, +2.05] | 21 (−1) |

- Δ 相对 clean，点估计；区间为**12 场景整簇配对 bootstrap**（10,000 次，seed 20261222，五条件共用同一重抽；所有 risk/coverage/AUROC/contrast 的 invalid draw=0；报告 2.5/97.5 分位，描述性，不作多重比较显著性）。
- 所有 risk 的 ΔCI 都跨 0：这四个压力条件在该 test 上**没有看到风险变差**；但 dilate2 与 right3 的 coverage CI 完全在 0 以下（−13.13 / −3.33 pp），**覆盖率代价是明确的**。erode2 覆盖 +3.96 pp；drop30 覆盖不变。
- **Clean 的 15.17% 是主 test 480 的既有 Phase I 子集风险（不是 6,085 整体的 7.03%）**；所以不可把这里的 15.17% 与全局混淆。所有对比都在同一 480 实例/同一场景上配对。
- Output-conditioned coverage：clean 31.18%、erode2 36.53%、dilate2 17.08%、right3 27.16%、drop30 31.39%。AUROC（全 480，无输出=−∞）保持 0.899–0.919；只会输出的 AUROC 0.893–0.919。fixed-coverage risk@25/50/75：clean 15.0/18.3/36.7%，erode2 15.0/14.2/34.2%，dilate2 15.8/18.3/40.8%，right3 13.3/15.8/35.6%，drop30 14.2/17.5/35.8%。完整表 `eval/stress_summary.csv`；bootstrap 表 `eval/stress_bootstrap_summary.csv`、`eval/stress_contrasts.csv`。

![Stress curves](figures/stress_risk_coverage.png)

**解释**：在这 480 个 test 实例的四个人工 mask/深度扰动下，冻结 τ* 的风险点估计略降，但所有 Δrisk CI 跨 0，不能称“改善”或“证明不变”。dilate2/right3 的覆盖下降，说明压力主要表现为**更少接受**（在分数分布/候选数变化下）。该结果对 Phase I 的“GT mask 条件”是一个有边界的稳健性补充，**不能外推为真实预测分割器鲁棒或其它数据集/深度缺失分布稳健**。

---

## 3. 验证与复现

- **协议**：`protocol.md` SHA256 `0559afb5afa1c4f02458007d126e99ab346da1f62f581562e329dcbd57b73423`；预注册 commit `135bd5e`，tag `pose-trust-ii-protocol-v1`；Codex APPROVE（v1.0 先 REVISE）。
- **C 防泄漏**：`tests/test_calibration.py` 覆盖 **17 场景 × 4 α = 68 折**：把该折所有 held-out `hit` 置空后重新调用 `fit_fold`，断言 threshold/fallback 与**逐 key 接受向量**都不变；另有整数边界（20 接受/1 错误刚好 5% 可行）、ties、无可行 fallback、dev 排除。
- **D 防泄漏/完整性**：选候选路径用 `predict.observation()` 只读 depth/mask/K，**GT 仅在选择后**才由 `frame()` 读取；`validate_stress.py` 先验证 5×480 唯一、空 score/无输出一致性、`selected/rank/stage/hit` 与 MSSD，再验证 Predictor 原精度 clean 480 个唯一 key 的 selected/rank/stage/hit/score/mssd 与 Phase I 一致；通过后才允许 `evaluate_stress.py`。`tests/test_stress_rules.py` 是指标/bootstrap smoke tests；完整选择语义由 2,400 条与旧 stress outcomes 的零 mismatch 验证。
- **测试**：`ppf_icp/.venv/bin/python -m pytest -q research/pose_trust_ii/tests` → **8 passed**。
- **实测运行**：C 约 1 s；D main 2,400 条用时约 **203 s**（6 workers；审计修正后重跑并逐字段一致）；原精度 clean 480 条首次约 **82 s**、最终重跑约 **76 s**；`evaluate_stress.py`（含 10,000 bootstrap）约几秒；输入 manifest/环境见 `manifest/sources.json`（Python 3.12.14、NumPy 2.5.5、OpenCV 4.14.0、Open3D 0.19.0、SciPy 1.18.1）。
- **旧结果未改**：`research/pose_trust/` 仍为 `d821575` 的内容；本分支 `research/pose-trust-ii` 新目录只有 `research/pose_trust_ii/`。复现命令见 [README.md](README.md)。

**关键文件**：`eval/calibration_summary.csv`、`calibration_thresholds.csv`、`stress_C_scores.csv`、`stress_summary.csv`、`stress_bootstrap_summary.csv`、`stress_contrasts.csv`、`stress_results.json`、`stress_validation.json`、`clean_precision_validation.json`、`clean_precision_compare.json`。图：`figures/calibration.png`、`stress_risk_coverage.png`、`stress_per_scene.png`。

## 4. 结论 & 下一步

1. **风险目标阈值不是免费保证**：cross-fitting 得到的平均风险只比目标高 0.2–1.8pp，但每 α 有 3–9/17 个场景超标，最差仍 25–33%；用其他场景选阈值不能替代按场景的风险控制/新场景验证。α=5% 要降到 12% 覆盖，证明高安全目标代价大。
2. **人工 mask/深度扰动下冻结阈值没有崩**：该 480 主 test 上风险点估计未升高，覆盖对 dilate2/right3 敏感，AUROC 仍高；但这只是 GT mask 人工扰动、单一 test 子集、一个 drop30 种子，不能叫“去 GT mask”或预测分割鲁棒。
3. **下一步（需新数据）**：真实预测 mask 前端、官方 BOP、独立场景/传感器、按场景/物体 conformal/风险控制（有足够校准样本）以及机器人端到端验证。不要把这 6,085 的 post-hoc 结果与 Phase I/Xuzhenpeng/Kanghan 的其他数据横比。
