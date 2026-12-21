# 方向 2 · 试跑三步后可否预测 ICP 达标？

[返回 S7 实验](../README.md) · [预测脚本](pilot.py) · [测试](test_pilot.py)

实验报告 `REPORT.md`、结果表 `summary.csv` 和配对区间 `paired.csv` 位于本地 `ppf_icp/results/study3/prediction/`。

## 复现

在 `ppf_icp/` 下执行。脚本读取旧归档，不需要解压。完整分析还需要方向 3 导出的 `results/study3/budget/early.csv`。本次环境为 Python 3.12.14、NumPy 2.5.5、SciPy 1.18.1、scikit-learn 1.9.1。

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python study3/prediction/pilot.py --early results/study3/budget/early.csv
.venv/bin/python -m pytest -q -p no:cacheprovider study3/prediction
```

省略 `--early` 可只跑基础模型，会覆盖同目录 CSV 和 meta.json，保留报告。完整结果应有十行方法记录。所有模型及标准化参数均在训练折内拟合，所有输入列见 `meta.json`。没有选择最佳参数或用测试场景校准概率。

## 输入与检查

- `results/reliability/splits.json` 中的 test 面板。每个实例以 key 标识，rank 为原 PPF 编号，起点为 1。固定已知物体 ID 和真实可见掩码。
- `results/reliability/measurements.zip` 中的 `measure/mesh75-s2r5vox/visible` 给出最多 20 个候选的初始位姿和最多 20 步鲁棒 ICP 终态。用 0.6、0.2、0.1、0.1 分别加权三维、掩码、深度、覆盖率特征，按初始分数从高到低取至多十个候选。
- `results/research2/evidence.zip` 的 `run/trace3` 提供上述全部候选的三步分数。新轨迹按 key 和 rank 对齐，要求 S₃ 误差不超 1e-8。模型不接触终态分数、真值误差、初始误差或真实可见度。
- 复现 P 时用 `results/research2/progress/test/outcomes.csv` 检查全部 480 例的入围集合、最终候选编号、初始或优化后阶段、MSSD 和达标状态。校验不参与模型拟合。
- 测试包括场景重抽 AUC 与带权 ROC-AUC 的一致性、留出标签改动不影响该折预测、同分处理、严格阈值、无候选计错以及全量回归。

## 输出

所有结果写至 `results/study3/prediction/`。每次运行只读入相同的主测面板。

| 文件 | 含义 |
|---|---|
| meta.json | 样本数、特征集、场景及随机种子 |
| candidates.csv | 每个候选的早期特征、折外预测、终态分数及误差、严格达标标签 |
| cases.csv | 每个实例每个方法的入围列表、Top-1/4、最终位姿编号、阶段和 MSSD |
| summary.csv | 池化 ROC-AUC，Top-1、Top-4 和最终命中实例数，分母均为 480 例，AUC 使用所有候选 |
| paired.csv | 方法减基线的点估计及场景重抽 95% 区间。命中率差以小数表示，乘 100 即百分点，AUC 差保留原尺度 |
