# 机器人何时应拒绝位姿？——有限预算 PPF+ICP 的风险–覆盖研究

**研究状态**：已完成（2026-12-22）。协议 v1.2 在**看到新结果之前**由 Codex 审阅并 APPROVE，随后 commit/tag/push 到 `research/pose-trust`（预注册提交 `3c3cbb9`，tag `pose-trust-protocol-v1`）。结果复核经 Codex `REQUEST_CHANGES` 后逐项修正，最终 **FINAL_REVIEW_PASS**；独立子代理 **AUDIT_PASS**（见 [REVIEW.md](REVIEW.md)）。  
**一句话结论**：

> 在固定的 research2 **C 管线**（初始综合分 Top-5 → robust ICP → post/pre 取高，6,085 个历史缓存请求，其中 5,964 个有输出）上，只用**可观测的最终联合分**，以 dev 冻结阈值 **τ\*=0.8232011479** 接受 **2,362/6,085 个请求**（占全部输出 2,362/5,964）。接受集合的严格错误率仅 **7.03%**，比**同场景、同接受数量的输出内随机接受**（36.63%）低 **29.60 个百分点**（17 场景整簇 bootstrap 95% 区间 [24.95, 34.78] pp；17/17 场景方向一致）。  
> 在一个 **158 例 residual 补充集**上，score Top-5 的点估计高于 votes Top-5：**97 vs 78**（净 +19 例、+12.03 pp；配对 24 vs 5），三场景方向一致；固定三场景内图像簇 bootstrap 95% 区间 [+5.36,+18.54] pp 是描述性区间，不是跨场景的显著性检验。  
> 但这不是可部署的安全阈值：**最差场景风险 22.75%、最差物体 50%**；跨 panel 风险从 1.42% 到 15.17% 不等。收益是真实的，绝对风险并不同质。

---

## 0. 先说清楚：它是什么、不是什么

- **实验 A（主）**：对已有 6,085 例缓存（test 480 + confirm 400 + holdout 304 + expand 4,901）的**预先指定历史再分析**。不是新的独立外部实验；C 组原本已有 3,697/6,085 成功。
- **实验 B**：对 **158 例 residual-instance** 的新推理补充检查。它们不是“从未用于任何分析”——6,900 标注中先限定 `visib_fract≥0.1` 得 6,666，再顺序排除 6,390 base、24 history、16 Imp2D3D、35 Xuzhenpeng primary、43 replication、0 xiyuxsh-init 得 158。158 例来自 **场景 1–3 的 83 张旧图**（134/158 与 dev 共享图；全部 83 图有旧实验使用；29/30 也出现在 later holdout/expand）。**只能叫 residual supplementary check，不能叫 external validation。**
- 两个实验都用 **已知物体编号 + 真值可见 mask**（与团队既有 T-LESS 研究相同）。**没有去 GT mask、没有预测前端、没有官方 BOP、没有真实机器人/抓取**。
- τ\* 是 dev 99 个有输出 C 分数的**中位数**，按协议只选一次；不是机器人安全容忍度，也**不是校准后的成功概率**。
- 只在 `research/pose_trust/` 新增内容；未改 main、原 `ppf_icp/` 代码或原 results。

**协议、审稿与运行记录**：[protocol.md](protocol.md) · [APPROVAL.md](APPROVAL.md) · [PROTOCOL_CHANGES.md](PROTOCOL_CHANGES.md) · `manifest/SHA256SUMS.txt`  
**版本注记**：`protocol.md` 的正文标题沿用了草稿字样 “v1.0/REVISED”，但冻结版本/commit/审稿记录均为 **v1.2**；以 SHA-256 `903046a5…` 和预注册 tag 为准（冻结文件不改，见 PROTOCOL_CHANGES）。
**代码入口**：[audit_splits.py](audit_splits.py) · [replay_cache.py](replay_cache.py) · [confidence.py](confidence.py) · [evaluate_risk.py](evaluate_risk.py) · [run_residual.py](run_residual.py) · [evaluate_residual.py](evaluate_residual.py) · [validate_shared_runner.py](validate_shared_runner.py) · [make_figures.py](make_figures.py)

---

## 1. 实验 A：6,085 例历史缓存的冻结风险–覆盖

### 1.1 冻结元素（不在评价集上改）

| 项目 | 冻结值 |
|---|---|
| 基础管线 | research2 **C**：初始综合分 Top-5 → robust ICP → post/pre 取高（允许回退）；无候选 = 无输出 |
| 特征权重 | `(0.6, 0.2, 0.1, 0.1)` = 3D / mask IoU / 深度 / 覆盖 |
| 成功定义 | strict **MSSD < 0.1 × diameter**（对称修正） |
| 主置信信号 | 最终选中位姿的 **final joint score** |
| τ\* | dev 100 例的 99 个有输出 C 分数的中位数 = **0.8232011479415311**；`score ≥ τ*` 才接受（含并列） |
| 评价集 | 6,085 例（test 480 + confirm 400 + holdout 304 + expand 4,901） |
| 主要基线 | **同场景、同接受数量的输出内随机接受**（O_s 个输出中抽 A_s 个） |

`score_final`、margin 和接受规则**只看可观测特征/票数/排名**；`hit/mssd/oracle/visible/valid` 等真值或标注衍生字段不进入 confidence，只用于事后评价与描述性分组。见 `tests/test_no_truth_leak.py` 与 §4。

### 1.2 主结果（N=6,085；有输出 5,964；正确 3,697）

| 量 | 值 |
|---|---:|
| τ\* | 0.8232011479415311 |
| 接受 / 全部 | **2,362 / 6,085 = 38.82%**（有输出中 39.60%） |
| 接受且正确 | **2,196** |
| 接受但错误 | **166** |
| 接受集合错误率 Risk | **7.03%**（precision **92.97%**） |
| 每 100 次请求 | 36.09 个正确接受、2.73 个错误接受、61.18 个拒绝 |
| 接受**全量有输出**（N=5,964）的错误率 | 1 − 3697/5964 = **38.01%** |
| 同场景输出内随机接受风险 R_random^out | **36.63%** |
| **ΔR = R_random^out − R_observed** | **+29.60 pp** |
| 场景整簇 bootstrap 95% CI（风险） | **[3.95%, 10.64%]** |
| 场景整簇 bootstrap 95% CI（ΔR） | **[24.95, 34.78] pp**（10,000 次重抽，无效 0） |
| 场景整簇 bootstrap 95% CI（覆盖率） | **[32.78%, 45.45%]** |
| 同场景随机接受的 Monte Carlo p（单侧） | **4.99975×10⁻⁵**（20,000 次，最小可达 1/20001；该值是模拟分辨率下限，不是 0）；全请求次要基线 p_all 同为此下限 |
| 逐场景方向 | **17/17 场景 ΔR_s^out > 0**（预注册门槛 ≥9/17） |
| 最差场景 | **scene 7**：accepted 167，risk **22.75%**，coverage 41.96% |
| 场景等权平均风险 | 6.71%（对应随机 37.26%；17 组有效） |
| 物体等权平均风险 | 8.32%（29/30 个物体有 accepted 组；object 8 的 accepted=0，risk 未定义，不计） |
| 留一场景 ΔR 范围 | **+28.26 ～ +30.82 pp**（全部仍为正） |
| 留一场景 risk 范围 | 5.83% ～ 7.48% |
| 留一场景 coverage 范围 | 37.70% ～ 40.83% |
| 全请求随机基线（次要系统级对照） | random_all **37.67%**，ΔR^all **+30.64 pp**（不是置信信号的主证据） |

**结论（按预注册判据）**：主输出风险低于同场景输出内随机基线，ΔR 的 95% 场景区间在 0 以上，且 17/17 场景 ΔR_s^out>0（≥9）。因此在这 17 个场景上，final joint score 具有接受/拒绝决策价值（有限范围，见下）。**但绝对风险在不同场景/物体间很不同**，不是统一的部署阈值或安全保证。

**审稿后探索性敏感性分析（非预注册）**：把随机对照进一步限制在“同场景+同物体”的 O_so 个输出内随机接受 A_so 个，随机风险为 **31.12%**，相对观察风险 7.03% 仍改善 **24.09 pp**（89 个 scene×object 组；事后计算，未纳入预注册检验，不得作确认性结论）。这减弱了“收益完全来自更偏爱某类物体”的质疑，但不替代按物体的风险报告。

![Risk-coverage](figures/risk_coverage.png)

### 1.3 风险并不均匀：跨 panel / 场景 / 物体 / 可见度

**Panel 级（同一 τ* 冻结，不重调）：**

| panel | n | accepted | coverage | observed risk | random_out risk | ΔR (pp) |
|---|---:|---:|---:|---:|---:|---:|
| test | 480 | 145 | 30.21% | **15.17%** | 49.88% | +34.71 |
| confirm | 400 | 141 | 35.25% | **1.42%** | 36.30% | +34.88 |
| holdout | 304 | 138 | 45.39% | **5.07%** | 32.53% | +27.46 |
| expand | 4,901 | 1,938 | 39.54% | **6.97%** | 35.40% | +28.44 |

- **方向一致**（每个 panel 都大幅优于同场景随机），但**绝对风险在 1.42%–15.17% 间变化**，说明一个全局阈值不能直接当安全阈值；需要按场景/物体校准或风险控制。
- **场景**：14/17 场景 risk<10%；但 scene 4=18.28%、15=19.64%、7=22.75%。完整的 17 行见 `eval/per_scene.csv` 与图。
- **物体**（完整见 `eval/per_object.csv`）：多数好，但 **object 26 risk 50.0%（86 个 accepted、43 个正确）**、object 18 risk 47.2%（72 accepted、34 错）、object 29 risk 33.3%（15 accepted）。**object 26 与 18 合计贡献 77/166 = 46.39% 的错误接受**；整体 7.03% 不能掩盖某些物体的高错误接受。object 8 没有 accepted，risk 为 NA，而不是成功。
- **可见度（只做事后描述，绝不作 confidence）**：低 <0.5：n=767，只接受 4 个、risk 75%（3/4 错误、1/4 正确）；中 0.5–<0.85：accepted 197、coverage 14.61%、risk 12.69%；高 ≥0.85：accepted 2,161、coverage 54.43%、risk 6.39%。阈值几乎不接受低可见输入（只接受 4 个、3 错 1 对）；不能据此称“安全侧偏置”，因为低可见里的这 4 个接受仍有 75% 风险。

![Per-scene](figures/per_scene.png)

### 1.4 校准与次要置信信号（全部预先定义，探索性）

**可靠性（非概率）**：按 final score 把 5,964 个输出等分为 10 组，最低分位的严格成功率 **1.01%**，最高分位 **95.47%**（`eval/calibration_deciles.csv`）；排序能力很强，但分数本身不是校准概率，不能把 0.823 读成“82.3% 成功”。

![Reliability](figures/reliability.png)

| 信号 | AUROC（6,085，缺失 −∞，Y 不变） | AURC（defined outputs） | n_defined | Risk @25% / 50% / 75% coverage（排序分析） |
|---|---:|---:|---:|---|
| **score_final（主）** | **0.906** | **0.138** | 5,964 | 6.57% / 9.14% / 21.21% |
| initial_best | 0.790 | 0.204 | 5,964 | 12.75% / 19.69% / 26.93% |
| initial_margin | 0.586 | 0.356 | 5,896 | 33.00% / 33.14% / 35.15% |
| final_margin | **0.367** | 0.471 | 5,896 | 53.39% / 52.01% / 44.23% |
| rule_agreement（C vs B） | 0.435 | 0.442 | 5,964 | 49.64% / 43.10% / 39.89% |

- **final_margin 的 AUROC 0.367 小于 0.5**：margin 大并不代表更可靠——不可把它当置信度。initial_margin 也只是弱信号。**“两个规则选择一致”也不是信心**（0.435）。
- 只有 **score_final** 与较弱的 **initial_best** 有排序能力。固定覆盖率点的风险是**排序曲线**，不是冻结阈值下可部署的数字；主阈值下 coverage=38.82%、risk=7.03% 才是预注册主工作点。
- 这些次级对比没有统计显著性检验；只作探索性描述。

![Signals](figures/signals_risk_coverage.png)

---

## 2. 实验 B：158 例 residual 补充复核

**协议**：158 清单指纹 `bc931c…ea5`（见 `manifest/residual_158_keys.txt`）；**同一实例只做一次 PPF 匹配**，两臂共享同一个最多 20 个候选的候选池与初始特征；`score` 臂选初始综合分 Top-5，`votes` 臂选 PPF 票数 Top-5；两臂各自做同样的 robust ICP（4000 模型采样）与 post/pre 取高；成功仍用 strict MSSD<0.1d。

### 2.1 配对结果（n=158）

| | votes 正确 | votes 错误 |
|---|---:|---:|
| **score 正确** | **73** | **24** |
| **score 错误** | **5** | **56** |

- score 命中 **97/158 (61.39%)**；votes 命中 **78/158 (49.37%)**；净 **+19 例 = +12.03 pp**。
- 丢弃/挽回：score 独有成功 **24**，votes 独有成功 **5**；both right 73；both wrong 56。
- 场景：scene 1 **40 vs 36**（+4；+5.26 pp），scene 2 **7 vs 3**（+4；+33.33 pp），scene 3 **50 vs 39**（+11；+15.71 pp）；**3/3 方向为正**。场景等权 **+18.10 pp**；物体等权 **+15.53 pp**；10 个物体中 7 个正、3 个持平（12、18、30）、0 个负。留一场景净差 **+9.09 ～ +18.29 pp**。
- 报告口径：按协议主报配对四格表；**图像在三个固定场景内成组 bootstrap**（10,000 次，seed 20261222）95% 区间 **Δ = [+5.36, +18.54] pp** 是**描述性**区间，只描述这 3 场景内的变化，不是跨场景的正式显著性检验。McNemar 双侧 p=0.000546 仅作忽略聚类的参考，不是主证据。
- **不得**把 158 与 6,085 合并来加强显著性；158 不分新场景。

![Residual paired](figures/residual_paired.png)

### 2.2 冻结置信阈值在 158 上的迁移（不重调）

- accepted **80/158**（coverage 全量 **50.63%**，有输出条件 51.28%；158 中有 2 个无候选、156 个输出）；accepted correct **56**，risk **30.00%**。
- 同场景输出内 random_out risk **42.82%** → **ΔR +12.82 pp**；全请求 random_all 43.42% → +13.42 pp。
- 结论：在 158 上冻结阈值也优于随机，**但风险 30% 比主评价集的 7% 高得多**；阈值不是可移植的安全线。样本小且选择偏差明确，只是补充检查。

### 2.3 一致性验证与复现

- 新共享 runner 与原有 `Predictor.predict` 在 **10 个实例、10 个物体、两臂共 20 次**逐一对照：候选 ranks、chosen rank/stage、score（<1e-9）、pose（<1e-6）全部一致，**mismatches=0**（`eval/predictor_consistency.csv`）。
- C 组回放：**6,085/6,085** 与归档 outcomes 的 `rank/stage/mssd/hit` 完全一致；合计 **5,710 post + 254 pre + 121 无输出**，hits **3,697**；dev 100→99 outputs，hits 52，median 与冻结 τ\* 完全相等；mismatches=0（`eval/replay_summary.json`）。
- 测试：`pytest research/pose_trust/tests` → **16 passed**（manifest 指纹/排除、公式、零接受 bootstrap、手算随机基线、真实缓存的无真值泄漏、实际 acceptance_mask/signal_order 回归、回放摘要）。
- **预注册执行偏离（必须披露）**：协议 §3 要求全量 B 前先做 ≥8 例、≥4 物体的两臂一致性检查；实际时间线是 B 全量 13:55:31–14:01:57 先跑完，汇总 14:02:16，才在 14:02:19 运行 `validate_shared_runner.py`（原脚本依赖完整 JSONL，且 `run_residual.py` 禁止限量）。**因此事前验证这一条没有按协议顺序执行**；事后 20/20 一致，加上独立复核（Codex 也独立复算 20/20 一致），只能事后降低实现风险，不能追溯满足预注册。B 仍保留为 **补充结果**，不宣称全部预注册流程已严格执行。详见 `PROTOCOL_CHANGES.md`。
- 运行时间（本机 M4 24GB，ppf_icp/.venv）：A 读取 2 个归档回放 + 分析约几十秒；B 158 例全流程墙钟 **385.9 s**（约 6.4 min，含逐物体 PPF 训练/读取、推理、GT MSSD 评价，不仅是推理；也不是离线实时性结论）；验证 20 次 arm-run **约 62 秒**（14:02:19–14:03:21）。
- **计时粒度限制**：`run_residual.py` 只分开保存共享的 PPF 匹配、共享初始特征，以及每个臂合并的“选择+精修+评分”时间；**没有把精修与评分分开分别计时**（协议原本要求分开记录）。事后不能凭汇总值拆开，故不编造分项值。已保存数据合计：共享匹配 43.78 s、初始特征 7.06 s、votes 臂 13.06 s、score 臂 13.24 s（合计 77.15 s）；其余是训练/读盘/评价等。

---

## 3. 结果怎么解释

### 3.1 支持的主结论（有边界）

1. **在固定的 C 管线上，最终联合分具有实例级“是否接受”的决策价值**：在总覆盖率 38.82% 下，接受集合的错误率是 **7.03%**；同场景同接受数量的**输出内**随机接受基线风险是 36.63%，所以相对低 **29.60 pp**（17/17 场景方向一致；场景等权风险 6.71%）。作为参照，全部 6,085 个请求不筛选的失败率是 1−3697/6085 = **39.24%**——它与 selective risk 的分母不同，不能写成同一覆盖率下的提升。
2. **候选排序与实例级可靠性不是同一件事**：final score 的 AUROC 高达 0.906，但两个 margin 和规则一致性基本没用（有的还低于 0.5）。不能把“分数高”“两法一致”直接当成可信。
3. **方向在 158 residual 上再验证**：score Top-5 比 votes Top-5 +12.03 pp，配对差 CI 不含 0（固定场景内图像簇）；冻结阈值仍优于随机（30.0% vs 42.8%）。这是**对 C 管线选择效应的补充复核**，不是对“risk–coverage 阈值还能保持 7%”的验证。

### 3.2 最响的反面事实（必须写进汇报/论文）

- **7% 是平均，不是保证**：最差场景 7 risk 22.75%，object 26 risk 50.0%（86 accepted），panel test risk 15.17% vs confirm 1.42%。如果用于机器人放行，必须按场景/物体分别设定风险预算，或做风险控制/校准；不能直接用单一 0.823 阈值宣称安全。
- **158 的 risk 30%**：在冻结阈值下，residual 上的风险高于主评价集（30% vs 7.03%），但仍优于其同场景输出内随机基线；其样本只有 3 个场景、83 图且与 dev 重叠，不能当外部确认。
- **没有预测 mask，没有真实验证**：所有结论仍是“已知物体编号 + 真值 visible mask”的条件实验。下一步需要把预测 mask 误差、漏检、实例匹配都计入，并复现这个 risk–coverage 结论。

### 3.3 统计与流程边界

- 6,085 是历史再分析，阈值 τ\* 只在 dev 100 例上选定；阈值仍可能对该 dev 小样本过拟合。我们报告了 4 个 panel 的差异，并用同一冻结阈值，没有在 evaluation 上重调。
- **原研究先用 dev 标签搜索并冻结了联合分权重 0.6/0.2/0.1/0.1**（见 `ppf_icp/experiments/README.md`/`report.py`）；本扩展只沿用该权重，τ\* 的中位数只用 dev final score、不看 hit。不能扩大成“整个历史管线从未使用过标签”。
- 17 场景 cluster bootstrap 只描述这 17 个场景；不是超总体抽样，MC p 也非多重比较修正后的确证（仅 1 个主比较 + 固定阈值）。
- 158 的 bootstrap 是在 3 个固定场景内按图重抽，不能泛化到新场景；McNemar 忽略了聚类，仅作参考。
- `final_margin`/`rule_agreement` 为探索性，结果与预设的“正向信号”不同——如实报告，不事后选信号。
- 由于运行后修复了 `scene_equal_random_out` 的派生字段 bug（`PROTOCOL_CHANGES.md` 记录），主数字没变；pre-run tag 的旧代码/哈希仍可审计。所有修复发生在写此报告前，未改协议定义。

---

## 4. 可复现与核验

```bash
cd "$HOME/Documents/ChatGPT/boston robot"
git switch research/pose-trust
git rev-parse HEAD   # pre-run protocol commit 3c3cbb9 + post-run results/report commit (see git log)
git tag --list pose-trust-protocol-v1

# 复核已有 manifest（只读；--write-manifest 会重写冻结记录，一般不需要）
ppf_icp/.venv/bin/python research/pose_trust/audit_splits.py
# 已有结果复算（不重跑 B 推理）
ppf_icp/.venv/bin/python -m pytest -q research/pose_trust/tests
ppf_icp/.venv/bin/python research/pose_trust/replay_cache.py --write
ppf_icp/.venv/bin/python research/pose_trust/evaluate_risk.py
ppf_icp/.venv/bin/python research/pose_trust/evaluate_residual.py
ppf_icp/.venv/bin/python research/pose_trust/validate_shared_runner.py
ppf_icp/.venv/bin/python research/pose_trust/make_figures.py
ppf_icp/.venv/bin/python research/pose_trust/posthoc_same_object_random.py  # 事后探索
# 如果要从头重新推理 158 例：不要直接调用默认 run_residual（会拒绝覆盖），
# 按 README 的“隔离重跑 B”使用 --out 新路径 + evaluate_residual --results/--outdir。
```

**输入**（SHA-256）：`measurements.zip` ≈ `884dda87…`，`evidence.zip` ≈ `1f3f16e6…`（完整见 `manifest/sources.json`）。**关键归档在本机 `ppf_icp/results/` 且被 gitignore**；不在仓库内，clone 后需先取得这两份（原实验 README/报告有来源）。  
**关键输出**：`eval/panel_C_scores.csv`（6,085 + dev）、`eval/risk_primary.json`、`eval/risk_signals.csv`、`eval/per_scene.csv`、`eval/per_panel.csv`、`eval/visibility.csv`、`eval/residual_summary.json`、`eval/residual_158_results.jsonl`、`eval/residual_by_scene.csv`、`eval/predictor_consistency.csv`、`eval/calibration_deciles.csv`。  
**图表**：`figures/risk_coverage.png`、`per_scene.png`、`reliability.png`、`signals_risk_coverage.png`、`residual_paired.png`。

---

## 5. 下一步（如果继续做）

1. **风险控制/按场景阈值**：把单一 τ\* 换成按场景/物体分组的风险预算或 split-conformal / LearnThenTest 式选择（需新外部场景/独立校准集）；用 risk–coverage + worst-group risk 作为新指标。
2. **去掉 GT mask**：用预测 mask（SAM-6D/CNOS/FoundationPose 等前端）重测 `score_final` 的 risk–coverage；把 mask 误差、漏检、实例匹配计入主分母。此研究完全未做，不要声称做了。
3. **学习/校准 confidence**：目前 final score 已强（AUROC .906），增益空间在于跨场景校准而非再调同一分数；new confidence 可加观测可见/噪声/一致性，但必须按场景嵌套验证并预先注册。
4. **扩展 158**：需要一个新的场景/新传感器或官方 BOP 之外的独立数据；158 只适合 pilot/复核，不足以作为确认。
5. **完整 R 报告**：把本报告与 `05_进度对齐`、团队四条 3D 线的机制性结论合并；不要把这 6,085 的风险–覆盖数字与 Xuzhenpeng 的 600+600 或 Kanghan 的 100 例横比。

---

*数据：T-LESS（Hodan et al., WACV 2017）按 CC BY 4.0；原数据、原代码与既有 results 属于 Boston_robot 团队。本扩展只使用已有归档与本地公开数据；无外部 API 数据进入结果。*
