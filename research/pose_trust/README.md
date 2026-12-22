# Pose-Trust｜有限预算 PPF+ICP 的拒答/风险覆盖研究

**问题**：当固定的 PPF+ICP 管线输出一个 6D 位姿后，系统能否仅凭**可观测分数**决定接受还是拒绝？阈值能否跨场景迁移？

> 这不是“又提出一个更强的 ICP”。它是对既有 research2 **C 组（robust、初始综合分 Top-5，6,085 例）** 的预先冻结历史的再分析 + 一个 158 例残留实例的补充复核。  
> **主实验 A 是历史缓存再分析，不是新独立实验**；**实验 B 的 158 例只算同一开发场景内的补充检查，不是独立外部验证**。我们不声称去 GT mask、官方 BOP 或 SOTA。

## 已冻结的协议

- [protocol.md](protocol.md) — v1.2 最终版（Codex 审稿三次，最终 **APPROVE**；见 [APPROVAL.md](APPROVAL.md)）
- [PROTOCOL_CHANGES.md](PROTOCOL_CHANGES.md)
- [manifest/](manifest/) — `residual_158.csv`、`residual_158_keys.txt`、`exclusions.csv`、`sources.json`、`SHA256SUMS.txt`
  - **158 指纹**：`bc931cbc0e711ded1f2230a5ced82b55ef2ff5922dbf3d8e29b8f03aa0590ea5`（排序键 + 每键 LF，SHA-256）
  - 6900 标注 → 6666 (`visib_fract>=0.1`) → −6390 base → 276 → −24 history → 252 → −16 Imp2D3D → 236 → −35 Xuzhenpeng primary → 201 → −43 replication → 158 → −0 init → **158**
- 冻结阈值 **τ\* = 0.8232011479415311** = 100 例 dev 的 99 个 C 组最终分中位数。**不**在评价集上重调。
- 主信号：`final score`（选中位姿的 4 特征加权分，权重 0.6/0.2/0.1/0.1）。
- 主随机基线：**同场景、同接受数量的输出内随机接受**；全请求随机基线只作次要（因为拒绝 121 个无输出本身会“改善”表面风险）。

## 复现（需要本地忽略的 2 个归档和 ppf_icp 环境）

```bash
cd "$HOME/Documents/ChatGPT/boston robot"
# 依赖：ppf_icp/results/reliability/measurements.zip, ppf_icp/results/research2/evidence.zip
#       (SHA-256 记录于 manifest/sources.json / protocol §1)
git fetch origin yiliawang/tless-ppf-icp xuzhenpeng/tless-ppf-icp-diagnostics icp-initialization-robustness

ppf_icp/.venv/bin/python research/pose_trust/audit_splits.py --write-manifest
ppf_icp/.venv/bin/python -m pytest -q research/pose_trust/tests
ppf_icp/.venv/bin/python research/pose_trust/replay_cache.py --write
ppf_icp/.venv/bin/python research/pose_trust/evaluate_risk.py
ppf_icp/.venv/bin/python research/pose_trust/run_residual.py
ppf_icp/.venv/bin/python research/pose_trust/validate_shared_runner.py
ppf_icp/.venv/bin/python research/pose_trust/make_figures.py
```

**注意**：被忽略的 `ppf_icp/results/` 归档不随仓库发布；缺失时脚本会明确指出路径。`measurements.zip` SHA `884dda87...`，`evidence.zip` SHA `1f3f16e6...`。  
脚本只读这些归档和原 `ppf_icp/` 代码，不写原目录；新增输出全部在 `research/pose_trust/eval/` 和 `figures/`。

## 文件

| 文件 | 作用 |
|---|---|
| `audit_splits.py` | 重建/核对 6900→6666→…→158 排除链和指纹，生成 manifest |
| `replay_cache.py` | 从缓存逐例复现 C 组选择/分数/标签，写 `eval/panel_C_scores.csv` |
| `confidence.py` | 只用可观测特征/票数的选中分数、margin、信号；不含真值入口 |
| `evaluate_risk.py` | 主风险–覆盖、随机基线、bootstrap、敏感性、信号 AUROC/AURC、校准表 |
| `run_residual.py` | 158 例共享候选池的 score/votes 两臂新推理（约 3–6 分钟 CPU） |
| `validate_shared_runner.py` | 与 `ppf_icp/experiments/predict.py::Predictor` 逐项对照（10 例、10 对象、两臂） |
| `make_figures.py` | 生成 figures 下 5 张图 |
| `eval/` | 结果表：`risk_primary.json`、`per_scene.csv`、`risk_signals.csv` 等 |
| `REPORT.md` | 结果、限制、结论 |
| `tests/` | manifest、分数/公式、无真值泄漏、回放 |

## 边界（先读）

- A：**已预先知道**历史 C 组总体 3697/6085 等；本协议是看到这些历史结果之后写的预指定再分析，不是盲法的新实验。
- 158：与 dev 共享 134/158 的图像；全部 83 张图有旧实验使用；29/30 在 later holdout/expand 出现过。**只能称 residual supplementary check**。
- 阈值 τ* 是 dev 中位数的工作点，**不是机器人安全容忍度**，joint score 也**不是校准概率**。
- 无 GT mask 去除、无新场景、无官方 BOP；如果结果不支持，就写成负结果/边界，不重新挑阈值或合并 panel 找显著性。

## 预注册顺序（时间线）

1. 协议 v1.0 → Codex `REVISE`（发现 276 不是未用；补 6 个来源，改 158）。
2. v1.1 → Codex `REVISE`（改输出内随机基线、零接受、缺失信号、起始 eligibility 顺序、措辞）。
3. v1.2 → Codex **`APPROVE`**（协议 SHA `903046a5...`；保存于 `APPROVAL.md`）。
4. **先 commit+tag+push protocol & manifest & code**，然后才运行 `replay_cache.py --write` 与 `evaluate_risk.py` / `run_residual.py`；原始运行结果不改写历史。
