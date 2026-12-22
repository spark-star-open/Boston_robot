# Pose-Trust IV-A｜Zero-shot YOLOE 检测器可行性门槛

这是 Phase IV（去掉 GT bbox prompt）的**检测可行性门槛**，不是完整无 GT 位姿实验。

- 协议 v1.0：`protocol.md`，自审（用户允许；Codex 21:51 限额）。基准 `research/pose-trust-iii@35fab9d`。
- 输入：同 480 test target / 334 RGB（splits.json["test"]）；GT `mask_visib` 只用于评分，不给检测器。
- 检测器：YOLOE-11s-seg + mobileclip_blt.ts（哈希见 `manifest/sources.json`），CPU FP32，conf=.1，imgsz=640；**12 个通用 prompt**（`small object`, `object`, `item`, `component`, `part`, `device`, `tool`, `hardware`, `industrial part`, `appliance`, `metal object`, `plastic object`）。
- 指标：每个目标 instance 与同图任意检测框的 best IoU；目标 recall@0.1/0.3/0.5；逐 prompt recall；图像层 boxes/GT 覆盖。**停止门槛：target recall@0.5 < 0.50 则不运行 PPF 全流程**。
- 输出：`eval/detections.csv`, `detection_summary.json`, `detection_by_prompt.csv`, `target_detection.csv`; `REPORT.md`。

复现（root `.venv` 用于 YOLOE，必须先有 weights）：
```bash
python research/pose_trust_iv/run_detector.py
python research/pose_trust_iv/evaluate_detection.py
python research/pose_trust_iv/make_figure.py
```
数据/归档路径同 Phase I–III；`ppf_icp/results/reliability/splits.json` 只读。
