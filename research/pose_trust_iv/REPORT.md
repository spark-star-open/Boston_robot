# Pose-Trust IV-A — zero-shot YOLOE 检测框可行性门槛（无 GT box）

**状态**：post-hoc 探索性 feasibility gate；**self-reviewed**（用户指示；Codex 21:51 限额、次日 00:11 恢复，未冒称 Codex 批准）。基准 `research/pose-trust-iii@35fab9d`，预注册 commit `96fc079`（tag `pose-trust-iv-protocol-v1`），旧分支/结果未改。  
**位置**：Phase IV 的第一步；只回答“能否用现成 zero-shot 检测器给出无 GT bbox 的候选”，不是完整无 GT 位姿/风险实验。

**一句话结果**：YOLOE-11s-seg（12 个通用 prompt 的并集）在 480 个 T-LESS target 上，**IoU≥0.5 的目标召回只有 29.38%（141/480）**，IoU≥0.3 为 34.58%，IoU≥0.1 为 61.25%，best IoU 均值 0.335。**低于预设 50% 门槛 → `FAIL_STOP`**；按协议不运行 PPF 全流程。现成 zero-shot 检测器不能直接充当 T-LESS 无 GT 前端的 bbox 来源；应改用 CNOS/SAM6D 或 T-LESS 训练过的检测器，并另立协议。

---

## 1. 设置（无 GT 输入；GT 仅评分）

- **数据**：Phase I/II/III 同 480 个 test target / **334 张唯一 RGB**（12 场景 4–15、20 objects），`splits.json["test"]`（SHA `ad9c3f2b…`）。GT `mask_visib` **只用于评分和计算 target bbox**；从不送给检测器。
- **检测器**：Ultralytics `yoloe-11s-seg.pt`（SHA `8e439445…`）+ `mobileclip_blt.ts`（SHA `a67804d1…`），CPU FP32，root `.venv`（Python 3.13.15 / torch 2.15.0 / ultralytics 8.4.216）；`conf=0.1, imgsz=640`。
- **固定 12 个通用 prompt**：`small object, object, item, component, part, device, tool, hardware, industrial part, appliance, metal object, plastic object`；逐图逐 prompt 预测，保留全部框，并集作为候选。prompt 集合来自事先的 20 图 pilot（同一 test 集子集，已在协议披露）；480 上不再调 prompt/阈值。
- 无 GT association；因为这是检测可行性 gate，**不运行** PPF/姿态 pipeline，因此没有 IV 的 risk–coverage 数字。

## 2. 结果（480 targets；GT 仅用于打分）

| 指标 | 结果 |
|---|---:|
| 目标 recall，IoU≥0.1（并集 12 prompts） | 61.25% |
| 目标 recall，IoU≥0.3 | 34.58% |
| **目标 recall，IoU≥0.5（主指标）** | **29.38%（141/480）** |
| 任何检测框的 target 占比 | — |
| best IoU 均值 / 中位 | 0.335 / 0.160 |
| best IoU 范围 | 0.000–0.991 |
| 检测框总数（334 图） | 1,365 |
| 框/图 mean / median / range | **4.09 / 4 / 0–12** |
| 无框图像 | 12 / 334 |
| 所有可见 GT 实例（2,131）的 image-level recall@0.5 | 32.52% |
| union 框匹配任一 GT（proposal precision@0.5） | 66.52% |

**逐 prompt（target recall@IoU≥0.5）**：`device` **13.96%**（最高）、`small object` 9.58%、`plastic object` 7.92%、`hardware` 4.17%、`metal object` 2.29%、`component` 1.04%、`industrial part` 0.63%、`appliance` 0.42%；`object`、`item`、`part`、`tool` 均为 **0%**。即使合并全部 12 prompt，也只有 **29.38%**。

- `best IoU` 中位仅 0.160：大多数 target 的最佳 box 甚至不构成中等定位。IoU≥0.1 的 61.25% 只是“碰得比较松”；在 IoU≥0.3 就跌到 34.58%。
- **Gate = FAIL_STOP**（规则：目标 recall@0.5 < 0.50 即停止）。没有开始 PPF、没有自动位姿/风险覆盖结论——避免以低召回检测器硬跑出不可解释的“方法结果”。
- 逐 target 见 `eval/target_detection.csv`；逐 prompt 见 `eval/detection_by_prompt.csv`；全部 1,365 框见 `eval/detections.csv`；统计 `eval/detection_summary.json`。
- 逐图检测：12 张图完全没有框；平均 4.09 框/图，说明不是“完全检测不到”，而是在这个 12 prompt 集合与分值下显著不足。

![Detection recall by prompt](figures/detection_recall.png)

## 3. 结论和下一步

1. **现成 YOLOE 通用 prompt 不能作为 Phase IV 的无 GT 前端**：最高单 prompt target recall@0.5 仅 13.96%，并集 29.38%。若直接接着做位姿，约 70.6% 的 target 根本没有一个 IoU≥0.5 的框，风险–覆盖结果会被检测漏检主导，不能说明分割/pose 方法。
2. 需要的是 **CNOS / SAM6D / 在 T-LESS 上训练过的 detector**（以及实例关联/漏检/误检处理）。下一步应选那类模型，做新的协议；不能把 GT IoU 选最佳检测框伪装成自动检测。
3. 本次仅验证检测前端；**没有**去 GT pose、没有自动 PPF 结果、没有新风险数字。Phase III 的 oracle-box MobileSAM 结果仍只在 GT bbox 条件下成立。
4. 对于团队汇报：这是一个有用的**负向可行性结果**——说明“GT mask → 真实预测 mask”最后一步卡在检测/实例定位，而不是分数阈值本身；为后续引入强检测器/训练数据提供理由。

## 4. 复现与文件

- 预注册：`protocol.md`（self-review；commit `96fc079`、tag `pose-trust-iv-protocol-v1`），`manifest/sources.json` 记录 splits/PhaseIII 基线/模型 SHA/prompt set。
- 命令（root `.venv` 与 ppf_icp `.venv` 分开）：`run_detector.py`（334 图 ×12 prompts；336.7s，1365 boxes）→ `evaluate_detection.py` → `make_figure.py`；3 项测试通过。
- 输出：`eval/detections.csv`、`detection_image_counts.csv`、`detection_meta.json`、`target_detection.csv`、`detection_by_prompt.csv`、`image_detection_summary.csv`、`detection_summary.json`、figure。
- 边界：20 图 pilot 参与了 prompt set 设计；480 上未再调；这不是独立验证，也不是完整 Phase IV。若需要正式发表，需独立 review / 更正规的 detector baseline（mAP/AP50 等）。
