# Pose-Trust｜有限预算 PPF+ICP 的拒答/风险覆盖研究

**问题**：当固定的 PPF+ICP 管线输出一个 6D 位姿后，系统能否仅凭**可观测分数**决定接受还是拒绝？阈值能否跨场景迁移？

> 这不是“又提出一个更强的 ICP”。它是对既有 research2 **C 组（robust、初始综合分 Top-5，6,085 例）** 的预先冻结历史的再分析 + 一个 158 例残留实例的补充复核。  
> **主实验 A 是历史缓存再分析，不是新独立实验**；**实验 B 的 158 例只算同一开发场景内的补充检查，不是独立外部验证**。我们不声称去 GT mask、官方 BOP 或 SOTA。

## 已冻结的协议

- [protocol.md](protocol.md) — v1.2 最终版（Codex 审稿三次，最终 **APPROVE**；见 [APPROVAL.md](APPROVAL.md)）。**版本注记**：冻结正文的标题仍写着草稿字样 “v1.0 (REVISED…)”，但文件哈希/commit/审稿记录均为 v1.2；冻结文件不改，以 SHA-256 `903046a5…` 与 tag 为准。详见 PROTOCOL_CHANGES。
- [PROTOCOL_CHANGES.md](PROTOCOL_CHANGES.md)
- [manifest/](manifest/) — `residual_158.csv`、`residual_158_keys.txt`、`exclusions.csv`、`sources.json`、`SHA256SUMS.txt`（**预注册快照**；最终代码/结果/图标见本目录 `SHA256SUMS.txt`）
- [REPORT.md](REPORT.md) — 结果、边界、事后修正与审稿后敏感性分析
  - **158 指纹**：`bc931cbc0e711ded1f2230a5ced82b55ef2ff5922dbf3d8e29b8f03aa0590ea5`（排序键 + 每键 LF，SHA-256）
  - 6900 标注 → 6666 (`visib_fract>=0.1`) → −6390 base → 276 → −24 history → 252 → −16 Imp2D3D → 236 → −35 Xuzhenpeng primary → 201 → −43 replication → 158 → −0 init → **158**
- 冻结阈值 **τ\* = 0.8232011479415311** = 100 例 dev 的 99 个 C 组最终分中位数。**不**在评价集上重调。
- 主信号：`final score`（选中位姿的 4 特征加权分，权重 0.6/0.2/0.1/0.1）。
- 主随机基线：**同场景、同接受数量的输出内随机接受**；全请求随机基线只作次要（因为拒绝 121 个无输出本身会“改善”表面风险）。

## 复现（需要本地忽略的 2 个归档和 ppf_icp 环境）

**需要的本地文件（都不会被本脚本修改）**：T-LESS 原始数据在 `ppf_icp/data/tless/`（`models_cad`/`models_eval`、`test_primesense/{scene}/depth|mask_visib|scene_gt*.json|scene_camera.json`）；被 gitignore 的两个归档 `ppf_icp/results/reliability/measurements.zip` 与 `ppf_icp/results/research2/evidence.zip`；`ppf_icp/results/reliability/splits.json`、`.../study/confirm/splits.json`、`.../study/holdout/splits.json`；`ppf_icp/results/obj2_cad_icp_screen/scene1_coarser_ppf.json`（history 的旧 PPF JSON）；以及三个远端队友分支（`git fetch` 后由 git show 只读）。如缺 T-LESS 原始数据，按原仓库 README 获取；本次未重新下载。

```bash
cd "$HOME/Documents/ChatGPT/boston robot"
git fetch origin yiliawang/tless-ppf-icp xuzhenpeng/tless-ppf-icp-diagnostics icp-initialization-robustness
ppf_icp/.venv/bin/python research/pose_trust/audit_splits.py   # 只审 manifest；--write-manifest 会重写冻结记录，通常不要跑
ppf_icp/.venv/bin/python -m pytest -q research/pose_trust/tests
ppf_icp/.venv/bin/python research/pose_trust/replay_cache.py --write
ppf_icp/.venv/bin/python research/pose_trust/evaluate_risk.py
```

**只复算已有 B 输出（无需重跑推理）**：

```bash
ppf_icp/.venv/bin/python research/pose_trust/evaluate_residual.py
ppf_icp/.venv/bin/python research/pose_trust/validate_shared_runner.py   # 需已有 residual_158_results.jsonl
ppf_icp/.venv/bin/python research/pose_trust/make_figures.py
ppf_icp/.venv/bin/python research/pose_trust/posthoc_same_object_random.py # 事后敏感性，非预注册
```

**隔离重跑 B（约 6.4 min；run_residual 拒绝覆盖已有文件）**：

```bash
ppf_icp/.venv/bin/python research/pose_trust/run_residual.py --out research/pose_trust/eval/rerun_158/results.jsonl
ppf_icp/.venv/bin/python research/pose_trust/evaluate_residual.py   --results research/pose_trust/eval/rerun_158/results.jsonl --outdir research/pose_trust/eval/rerun_158/eval
# 若要用图重画/覆盖标准路径，请先在独立 worktree 或备份后复制；不要在正式 eval 上覆盖。
```

**注意**：被忽略的 `ppf_icp/results/` 归档不随仓库发布；缺失时脚本会指出路径。`measurements.zip` SHA `884dda87...`，`evidence.zip` SHA `1f3f16e6...`。  
脚本只读这些归档和原 `ppf_icp/` 代码，不写原目录；新增输出全部在 `research/pose_trust/eval/` 和 `figures/`。`eval/` 的分数是**从 features 重建**的；原历史 outcomes 没有 score 列，回放一致的是 rank/stage/mssd/hit。

## 文件

| 文件 | 作用 |
|---|---|
| `audit_splits.py` | 重建/核对 6900→6666→…→158 排除链和指纹，生成 manifest |
| `replay_cache.py` | 从缓存逐例复现 C 组选择/分数/标签，写 `eval/panel_C_scores.csv` |
| `confidence.py` | 只用可观测特征/票数的选中分数、margin、信号；不含真值入口 |
| `evaluate_risk.py` | 主风险–覆盖、随机基线、bootstrap、敏感性、信号 AUROC/AURC、校准表 |
| `run_residual.py` | 158 例共享候选池的 score/votes 两臂新推理（约 6.4 分钟含训练/评价） |
| `evaluate_residual.py` | 读取 158 JSONL，配对表、分层图像 bootstrap、冻结阈值迁移（支持 `--results/--outdir`） |
| `posthoc_same_object_random.py` | **事后**（非预注册）同场景同物体随机基线敏感性 |
| `validate_shared_runner.py` | 与 `ppf_icp/experiments/predict.py::Predictor` 逐项对照（10 例、10 对象、两臂） |
| `make_figures.py` | 生成 figures 下 5 张图 |
| `eval/` | 结果表：`risk_primary.json`、`per_scene.csv`、`risk_signals.csv` 等 |
| `REPORT.md` | 结果、限制、结论 |
| `tests/` | manifest、分数/公式、零接受 bootstrap、真实缓存的无真值泄漏、回放摘要（16 passed） |
| `APPROVAL.md` / `PROTOCOL_CHANGES.md` | Codex 审批原文摘录、协议变更/执行偏离/事后修正记录 |

## 边界（先读）

- A：**已预先知道**历史 C 组总体 3697/6085 等；本协议是看到这些历史结果之后写的预指定再分析，不是盲法的新实验。
- 158：与 dev 共享 134/158 的图像；全部 83 张图有旧实验使用；29/30 在 later holdout/expand 出现过。**只能称 residual supplementary check**。
- 阈值 τ* 是 dev 中位数的工作点，**不是机器人安全容忍度**，joint score 也**不是校准概率**。
- 无 GT mask 去除、无新场景、无官方 BOP；如果结果不支持，就写成负结果/边界，不重新挑阈值或合并 panel 找显著性。
- 联合分权重是原研究在 dev 标签上搜索后固定的（本扩展只是沿用），不能声称整个历史管线没有使用过标签；本次 τ* 中位数只看 dev 的 final score、不看 hit。
- 原始 seed、标签、评估代码归原研究所有；本目录只新增分析与 158 例新推理。

## 预注册顺序（时间线）

1. 协议 v1.0 → Codex `REVISE`（发现 276 不是未用；补 6 个来源，改 158）。
2. v1.1 → Codex `REVISE`（改输出内随机基线、零接受、缺失信号、起始 eligibility 顺序、措辞）。
3. v1.2 → Codex **`APPROVE`**（协议 SHA `903046a5...`；保存于 `APPROVAL.md`）。
4. **先 commit+tag+push protocol & manifest & code**，然后才运行 `replay_cache.py --write` 与 `evaluate_risk.py` / `run_residual.py`；原始运行结果不改写历史。
5. **执行偏离（必须读）**：B 的“全量运行前先做 ≥8 例/4 物体一致性检查”没有按顺序完成——B 全量先跑完（13:55–14:01），验证脚本 14:02 才跑（因为验证脚本依赖完整 JSONL）。事后 20/20 一致并有独立复核，但不能追溯满足预注册；详见 `PROTOCOL_CHANGES.md` 与 REPORT §2.3。B 只作补充结果。计时也没有按协议把精修与评分分开，已如实披露。
6. 事后修正（非预注册）：bootstrap 的零接受 coverage 定义修正、两张图修正、同场景同物体随机基线（仅探索性）。见 PROTOCOL_CHANGES。
