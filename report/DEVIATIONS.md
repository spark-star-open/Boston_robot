# 预注册偏离与工程事件记录

## D001 — OpenCV 二进制 PLY 读取损坏（v1.0 → v1.1）

- **发现时间**：2026-12-20 约 19:14–19:16（Asia/Shanghai），第一次主实验运行中。
- **现象**：object 2 的29个实例在 `ADD-S` 评价时抛出 `ValueError: data must be finite, check for nan or inf values`。错误出现在 `cKDTree(gt)`。
- **定位**：`cv2.ppf_match_3d.loadPLYSimple(..., 0)` 对官方 `models_eval` 的二进制 PLY 返回了数值高达约 `1e38` 的垃圾值和 NaN。相同函数的 ASCII CAD 读取经独立解析器交叉核对是正确的。因此根因是 v1.0 所选读取器不适用于该二进制文件，不是数据造假、传感器噪声或位姿算法产生 NaN。
- **立即处置**：停止运行；将未完成的 v1.0 尝试整体作废，并从所有统计与图表中剔除；没有使用其中任何指标。原始失败日志只留在作者本地审计区（不随本发布分支上传），属于被作废的工程尝试，不是正式样本失败。
- **修复**：新增 `src/ppf_icp/ply.py`，按 PLY 头显式解析 ASCII 与 binary_little_endian 顶点；替换 PPF CAD 和评价用 `models_eval` 的读取调用。验证全部30个物体的 CAD 顶点数、坐标范围与 `models_info.json` 一致；全部 `models_eval` 顶点有限且在官方包围盒内。添加真实数据测试。
- **不变项**：600个主样本及重复样本清单未变；PPF/ICP输入（CAD与真实深度）未变；算法、参数、指标、阈值、统计与探索分析口径未变。`protocol_version` 更新为 `1.1`，重写冻结哈希。
- **重跑规则**：正式 v1.1 主实验在新目录 `artifacts/runs/primary_v1.1/` 从头运行600例，不续跑、不合并 v1.0 的损坏记录。
- **审计**：v1.0 的作废原始运行与失败日志只留在作者本地审计区、不随本发布分支上传。这是对评价端软件缺陷的修正，不是根据结果改变研究假设；正式 v1.1 原始记录完整公开在 `artifacts/runs/primary_v1.1/`。
