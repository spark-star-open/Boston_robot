# S7 的三个 ICP 实验

[候选筛选结果](../experiments/RESULTS.md) · [迭代预算实验](../experiments/RESEARCH2.md) · [收敛预测](prediction/README.md)

本轮报告 `REPORT.md` 和配对差值图 `effects.png` 保存在本地 `ppf_icp/results/study3/`，未随仓库发布。

三个实验都在已有 T-LESS 观测上进行。验证目标依次是逐例复现历史 C 和 P，检验 100 步总上限下的 S7 分配策略，以及检验前三步的可观测量能否改善筛选。所有输出写至 `ppf_icp/results/study3/`，原归档只读。该结果目录受项目原有 Git 忽略规则覆盖。

## 从项目归档复现

在 `ppf_icp/` 下运行。实验环境为 Python 3.12.14、NumPy 2.5.5、SciPy 1.18.1、Open3D 0.19.0、opencv-contrib-python 4.14.0.94、scikit-learn 1.9.1、Matplotlib 3.11.2 和 pytest 9.2.0。绘图需系统提供中文字体。无需安装新依赖。工作区现有两轮归档、旧逐例 CSV 及 `data/tless/` 中的 CAD 模型、深度图、可见掩码、内参和位姿标注都须保留。脚本会读取归档中的代码，请只使用已核验的本地版本。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
(cd results/reliability && grep -E ' (measurements|experiment_source)\.zip$' SHA256SUMS.txt | shasum -a 256 -c -)
(cd results/research2 && shasum -a 256 -c SHA256SUMS.txt)
mkdir -p results/study3/legacy
unzip -qn results/reliability/experiment_source.zip -d results/study3/legacy
unzip -qn results/research2/new_source.zip -d results/study3/legacy
.venv/bin/python study3/protection/replay.py
.venv/bin/python study3/budget/measure_tracks.py --workers 6 --overwrite
.venv/bin/python study3/budget/compare.py
.venv/bin/python study3/budget/timing.py
.venv/bin/python study3/prediction/pilot.py --early results/study3/budget/early.csv
.venv/bin/python study3/figure.py
.venv/bin/python -m pytest -q -p no:cacheprovider study3
PYTHONPATH=src .venv/bin/python -m pytest -q -p no:cacheprovider tests
```

已有同版轨迹时可省略 `--overwrite`，程序将跳过已写入的逐例 NPZ。输入、代码或参数变化时应重建全部轨迹。计时在单独进程顺序执行，受设备和实时负载影响。运行脚本会更新 CSV 和图，Markdown 为本次结果的静态记录。

## 判定和复核

- [候选保护脚本](protection/replay.py)逐条检查两种旧方案的入围集合、最终候选编号、初始或终态、误差及命中。报告列出之前有争议的 227 个实例和其余实例的变化。
- [轨迹测量脚本](budget/measure_tracks.py)调用原求解器的可见面和鲁棒更新函数，为[预算比较](budget/compare.py)重新计算轨迹。每个 `budget/traces/<key>.npz` 的 `tracks` 按 PPF 顺序、步骤 0–22、指标排列。五个指标依次为联合分、MSSD（mm）、旋转更新（rad）、位姿平移向量的变化长度（mm）、更新前匹配点欧氏距离的均方根（mm，无匹配时记 5）。初始时后三项是占位零。提前停止后向后延用最后记录，停步的更新为零。`attempts` 含触发早停的那次检查。
- `compare.py` 的选择函数只获得初始分和每一阶段结束时的分数。MSSD 只用于事后判定。回放核对 C、P、S10、G 共 1,920 条旧记录。`timing.py` 在抽取的实例上重新调用原版 `refine_visible`，每一阶段真实续跑并核对回放。
- [收敛预测](prediction/README.md)以原编号对齐新旧候选。训练折内拟合标准化和分类器。只用前三步及初始观测预测，终态得分只用于入围后的最终选择。预测的 480 例与预算实验相同，均属于保护实验的 6,085 例子集。
