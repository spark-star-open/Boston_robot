# Pose-Trust III — Oracle-box-prompted MobileSAM mask transfer with known object identity

**状态**：post-hoc 探索性 follow-up（2026-12-22）。**同 480 个主 test 实例、已看过 Phase I/II 结果**，不是独立验证。协议 v1.1 经 Codex 两轮审稿（v1.0 REVISE → v1.1 APPROVE），预注册于 `research/pose-trust-iii` 的 commit `7ac33fd`（tag `pose-trust-iii-protocol-v1`）之后才运行 Phase III。旧分支、旧标签和 main 未改。

**准确名称**：**Oracle-box-prompted MobileSAM mask transfer with known object identity**。在 **GT 指定目标实例、已知物体身份、GT 可见区域紧致边界框** 条件下，MobileSAM 仅从 RGB 图像生成预测掩码；**GT 掩码像素不进入预测臂的位姿选择**。这是真实分割模型生成的预测掩码，但 prompt 是 oracle box，**不是完全去 GT mask、不是自动检测器**；结论只能覆盖这一 480 实例、这个分割器/框 prompt 设置。

**一句话结果**：480 张掩码的 IoU 中位 **0.872**（均值 0.801），无空/缺失掩码。冻结 τ\*=0.8232011479415311 下，GT-mask 对照：145 accepted / 22 wrong / risk **15.17%** / coverage 30.21%；预测掩码：140 accepted / 24 wrong / risk **17.14%** / coverage 29.17%。**点估计（预测−GT）风险 +1.97pp（95%CI −2.00～+5.89），覆盖 −1.04pp（−3.18～+1.46）；整体命中 230→216（−14，ΔhitsPer480 95%CI −25.44～−3.93）。** 该结果不支持“预测掩码保持原效果”，也不称风险“显著变差”。整体命中 230→216（−14）；ΔhitsPer480 点估计 **−14.00**，配对场景 bootstrap 描述性 95%CI **[−25.44, −3.93]**，完全位于零以下。风险点估计增加 1.97pp，区间跨零，不能据此认定风险等效或非劣效。所有 CI 为描述性场景 bootstrap，不作正式显著性检验。

---

## 1. 设置与 oracle 边界

- **模型**：Ultralytics MobileSAM `mobile_sam.pt`，SHA-256 `6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f`，来源 <https://github.com/ultralytics/assets/releases/download/v8.4.0/mobile_sam.pt>。root `.venv`: Python 3.13.15, PyTorch 2.15.0, torchvision 0.29.2, Ultralytics 8.4.216, OpenCV 4.14.0, NumPy 2.5.5；CPU FP32；8 torch threads；单张平均 0.449s（合计 221s）。位姿环境：`ppf_icp/.venv` Python 3.12.14，OpenCV 4.14.0, Open3D 0.19.0, NumPy 2.5.5。
- **数据**：固定 `splits.json["test"]` 的 **480 个唯一实例**、12 场景（4–15）、334 张 RGB、20 个物体；GT `mask_visib` 仅用于（i）取 prompt bbox、（ii）mask 质量评估；GT `scene_gt` 只在选定候选后读取。历史结果已使用同 480 个实例、334 张 RGB 图像（Phase I/II），不构成新增样本。
- **Mask 生成（冻结规则）**：cv2 读 BGR 原图；prompt = GT visible mask>0 像素的 inclusive `[xmin,ymin,xmax,ymax]`，无 padding、单框；MobileSAM CPU FP32，`imgsz=1024`, `conf=0.25`（严格 `pred_scores > 0.25` 的内部质量过滤），`multimask_output=False`，`mask_threshold=0.0`；返回 bool mask 必须与原图同为 720×540，不自行插值/形态学。`mask_missing` 与 `mask_empty` 分开登记；缺失/空掩码保留在 480 分母内，不用 GT 回退；异常/多掩码/错尺寸即停。实际 480 条 `mask_empty=0`, `mask_missing=0`。
- **Pose 臂**：原精度 `Predictor.predict(depth, predicted_mask, K, mode='robust', top=5, rule='score')`（权重 .6/.2/.1/.1；top5 初始分 → robust ICP → post/pre 取高）。预测臂用 `predict.observation(..., mask_file=predicted_path)`；GT 对照臂用 `index=j`（GT mask）。两者都只读 depth/mask/K 后，**选完候选才**用 `frame(r)` 读 GT pose 并算 MSSD。冻结 **τ\*=0.8232011479415311** 不变。

## 2. Mask 质量（n=480）

| 指标 | mean | median | min | max |
|---|---:|---:|---:|---:|
| mask IoU | **0.801** | **0.872** | 0.090 | 0.971 |
| recall（交/GT面积） | 0.906 | 0.944 | 0.328 | 0.998 |
| precision（交/预测面积） | 0.868 | 0.933 | 0.107 | 0.995 |
| area ratio（预测/GT） | 1.109 | 1.015 | 0.550 | 4.118 |

IoU 分箱：`<0.5` **41**、`0.5–<0.75` **81**、`0.75–<0.9` **183**、`≥0.9` **175**；`mask_empty=0`、`mask_missing=0`。预测掩码略偏大（平均面积 1.11× GT visible），41 个实例 IoU<0.5——不能只把 mask 当“完美替代”。

描述性关联：预测命中实例的平均 IoU **0.889**，预测未命中 **0.729**；但 IoU 不是决策输入。按 `(GT hit, pred hit)` 分组的平均 IoU：both 0.897（n=176）、GT only 0.814（n=54）、pred only 0.854（n=40）、both miss 0.707（n=210）。这是事后描述，不是调参依据。

![Mask IoU](figures/mask_iou.png)

## 3. 冻结阈值的接受结果（n=480；无输出自动拒绝）

| arm | outputs | hits（全480） | accepted | correct | wrong | coverage | risk | precision | AUROC(all 480) | AUROC(outputs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GT mask（Phase II 对照） | 465 | 230 | 145 | 123 | **22** | 30.21% | **15.17%** | 84.83% | 0.8990 | 0.8925 |
| MobileSAM predicted | 476 | 216 | 140 | 116 | **24** | 29.17% | **17.14%** | 82.86% | 0.9029 | 0.9014 |

- Accepted 减少 **5**；accepted correct 减少 **7**；accepted wrong 增加 **2**；overall hits 减少 **14**（230→216），outputs 增加 **11**（465→476）；output-conditioned coverage 31.18%→29.41%。这些是同一 480、同一 oracle prompt/模型规则下的配对变化。
- **Paired contrast（pred − GT；点估计；95%CI 为 12 场景配对 bootstrap）**：

| 量 | 点估计 | 95% CI（描述性） |
|---|---:|---|
| Δrisk（pp） | **+1.97** | [−2.00, +5.89] |
| Δcoverage（pp） | **−1.04** | [−3.18, +1.46] |
| ΔAUROC(all) | +0.0039 | [−0.0171, +0.0250] |
| ΔAUROC(outputs only) | +0.0088 | [−0.0150, +0.0307] |
| Δwrong per 480 | +2.00 | [−4.49, +7.96] |
| **Δhits per 480** | **−14.00** | **[−25.44, −3.93]** |
| Δhits（原始计数） | −14 | —（bootstrap 用 per480 归一化） |
| Δoutputs | +11 | 点估计（未预设 CI） |

- Δrisk 和 Δcoverage 的区间跨 0：本样本**不能证明风险变差或等效**。在这 480 个实例上，整体命中由 230 降至 216，减少 14 个；ΔhitsPer480 的配对场景 bootstrap 描述性 95% 区间为 [−25.44, −3.93]，完全位于零以下。风险点估计增加 1.97pp，区间跨零，不能据此认定风险等效或非劣效。
- **12 场景配对 bootstrap**：10,000 次、seed 20261222、`np.random.default_rng`；每次场景有放回重抽（N_b 随场景大小变化，本数据 N_b 范围 323–729）、两臂共享同一次抽样；`coverage=A_b/N_b`, `risk=W_b/A_b`, `wrongPer480=480W_b/N_b`, `ΔhitsPer480=480(H_pred,b−H_GT,b)/N_b`；两臂独立 key→row 映射，差值只用同时有效 draw；本次所有 contrast 的 valid=10,000/invalid=0。描述性，不作正式显著性/等效性检验。
- **AUROC caveat**：两 arm 的 hit 标签和可输出集合都变化；ΔAUROC 不代表纯“置信度排序能力”变化，不能把 0.903 vs 0.899 夸大为改善。
- 完整逐场景 A/C/W/cov/risk：`eval/predmask_by_scene.csv`；全量状态表与 all-480/ output-only AUROC：`eval/predmask_results.json`。

### 3.1 状态迁移（GT→预测；三态）

| GT\pred | accepted_correct | accepted_wrong | rejected |
|---|---:|---:|---:|
| accepted_correct | **97** | 8 | 18 |
| accepted_wrong | 3 | **15** | 4 |
| rejected | 16 | 1 | **318** |

Hit 2×2：both hit **176**、GT-only **54**、pred-only **40**、both miss **210**（净 −14 hit）。即 54 个原本正确的位姿被预测 mask 弄错，另有 40 个原本错误变正确；“状态保持”仅 97+15+318。

![Risk–coverage](figures/predmask_risk_coverage.png)

## 4. 硬验证、防泄漏与复现

- **同精度 GT 控制复现**：新 `run_predmask.py --source gt` 的 480 条与 Phase II `eval/clean_predictor_scores.csv`（SHA `1ac96f8b…`）逐键比较：selected/rank/stage/hit 全一致，max|Δscore|=0、max|ΔMSSD|=0；15 条无输出 n_ppf=0、selected=[]、rank/stage/score/mssd 空、hit=0（`eval/predmask_validation.json` ok=true）。这是新代码与原精度的硬连接。
- **GT 只在选择后读**：预测臂用 `observation(..., mask_file=pred_mask_path)`；GT 对照用 `index=j`；`predict_choice` 只接收 predictor/depth/mask/K，GT 由 `frame(r)` 在候选确定后读取。`tests/test_no_gt_selection.py` 实际用 fake Predictor/observation/frame 验证调用顺序 **observation→predict→frame**，防止选择前读 GT。
- **掩码完整性**：480 个 `pred_masks/{key}.png` 均保存（lossless），逐文件 SHA-256 与 `mask_quality.csv` 记录一致，`pred_area` 与实际 PNG 面积一致；`mask_missing/mask_empty` 区分；`eval/predmask_validation.json` 全部通过。
- **测试**：`ppf_icp/.venv/bin/python -m pytest -q research/pose_trust_iii/tests` → **8 passed**（bbox/质量公式、零接受/无输出、bootstrap 乱序不变、不等场景大小、重复场景、零接受无效统计、`predict_choice` 无 GT、观测→预测→GT 顺序）。
- **数据/模型 manifest**：`manifest/sources.json` 记录协议、Phase II 基线、splits、Phase II clean、模型 URL/完整 SHA、两环境版本、T-LESS 清单摘要；`eval/mask_generation_meta.json` 记录模型实际路径与首次调用后的 `conf=0.25, imgsz=1024, mask_threshold=0.0, torch_threads=8`。
- **执行时间**：MobileSAM 480 张 221.0s（含读图/保存）；GT control 480 条 128s（与 mask 生成并行）；预测 arm 480 条 87.9s（6 workers）；evaluate 约 3s。
- **预注册顺序**：协议 v1.1 在 commit `7ac33fd` / tag `pose-trust-iii-protocol-v1` 之前提交推送后，才开始运行 480 分割、GT control、pred 臂、验证与统计。旧 `research/pose-trust`、`research/pose-trust-ii` 和 main 未改。

## 5. 解释与边界

- 这是 **真实分割模型（MobileSAM）生成的预测掩码**，但属于 **oracle-box-prompted + 已知物体身份 + GT 实例**；不是全自动检测、不是完全去 GT mask，不能外推到真实分割前端/检测器的漏检、误检或实例关联。
- 在该 480 实例、该模型/框 prompt 下，掩码质量平均较高但长尾存在；冻结阈值下 **整体命中下降、风险点估计略升**。不能宣称统计等效/非劣效，也不能只拿 risk CI 跨 0 称“安全”。
- 预测掩码使 outputs 从 465→476，但 hits 减少；AUROC 点估计持平/略升，必须在 hit 标签变化的 caveat 下报告，不能称“排序能力提升”。
- 下一步（Phase IV）才是无 GT prompt 的对象发现/自动分割：需要检测器输出 bbox、漏检/误检、实例关联，不能用 GT IoU 选最佳 mask 冒充自动分割。
- 仍无官方 BOP、机器人/抓取或外部数据集；Phase III 为 post-hoc 同数据研究。
