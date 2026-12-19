# 第二轮 · 有限迭代预算下的 T-LESS 六自由度位姿估计

本轮新增模块与既有实验并列，原来的 12 页演示稿与上一轮测量归档保持不变。结果入口为 `results/research2/REPORT.html` 和 `REPORT.md`。原始数据许可与使用范围沿用 T-LESS。仅输入已知对象 ID、CAD、深度、内参和给定可见掩码。实验使用参考掩码，未测试前端检测或自动分割。距离均为毫米。

## 查表

- `progress/lock.json` 固定了开发集选出的 λ、β、外部深度强度与原评分权重。网格表在同目录。各面板下 `summary.csv` 按可见度分层，`outcomes.csv` 含逐例选择，`paired.csv` 含按场景配对重采样区间，`recovery.csv` 按原 C 的成败分解。PPF 序号从 1 起，缓存内部序号从 0 起。
- `diversity/` 包含聚类对照、旧数据参数复算与候选分析。`adaptive/` 给出按票数与按联合分选择时各求解器独有的成功案例。`learn/` 为冻结模型。`transfer/` 为增加样本和成对排序的探索性复核。
- `cascade/` 更换求解器及试探宽度。`stress/` 固定同一批候选，拆分深度约束。`route/` 检查第二种 PPF 采样密度。`audit/` 在场景 4–20 的所有合格目标上按唯一键汇总。`live/` 为按对象平衡抽样的单进程计时。
- `evidence.zip` 含新增的 `cache/fresh`、`cache/expand` 和 `run` 下逐候选证据。`new_source.zip` 只含本轮新增文件。两个包和上一轮的 `measurements.zip` 配套。随附 `SHA256SUMS.txt` 可在结果目录内运行 `shasum -a 256 -c SHA256SUMS.txt` 核验。模型为本地 joblib 序列化文件，只应加载可信来源的文件。

## 环境及数据

以项目的 `ppf_icp` 目录为工作目录。使用 Python 3.12 和 `results/research2/requirements.txt` 中固定的版本。另建空工作目录以隔离中间文件。在 `TLESS_ROOT` 下准备 `models_cad/`、`test_primesense/`，使用 BOP19 子集每场景 50 张深度图，对应可见掩码、相机参数和标注。不要混入完整测试集的其余帧。下列命令假定已激活实验环境。

```bash
export PYTHONPATH=src:experiments
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export TLESS_ROOT="$PWD/data/tless"
work=$(mktemp -d)
export RELIABILITY_OUT="$work/cache" NEXT_ROOT="$work/run"
unzip -q results/reliability/measurements.zip -d "$RELIABILITY_OUT"
```

### 从已有证据核对

```bash
unzip -q results/research2/evidence.zip -d "$work"
python experiments/panel_audit.py
python experiments/stage_cases.py
python experiments/stage_report.py
python -m pytest -q -p no:cacheprovider tests
```

一例无参考位姿推理可执行下列命令。用 `--mask-file` 替代 `--mask-index` 可读取自己的单通道掩码。程序会读取锁文件，首次调用先训练该物体的 PPF，不含训练的耗时单独返回。

```bash
python experiments/live_stage.py --scene 4 --image 166 --object 8 --mask-index 1 --arm F
```

### 从上一轮缓存重新计算

另取空的工作目录，只解压上一轮测量。需要完全重建时可运行以下脚本。批处理程序每例原子写入，重复使用已有最优参数的实验应跳过冻结步骤。更换模型、数据、求解器代码或参数时请改用新的空输出目录，避免沿用不匹配的缓存。所有 CPU 并行任务完成后单独运行实时计时。

```bash
bash experiments/research2.sh
```

## 各组含义

原始 A 对应上一轮 `primary/test/summary.csv` 的 C 行，使用旧 PPF 和原 ICP，限主测。以下组使用面采样 PPF，间距比例 0.075，步长 2，2 mm 体素，最多 20 个候选。真值位姿仅用于离线标注与评估。所有同分情况优先优化后位姿，再优先较低 PPF 序号。仅在最终保留的候选中允许回退。判定采用 CAD 顶点上的 MSSD 严格小于 0.1 倍物体直径，连续对称按 0.5 度离散。未生成候选计失败。

| 组 | 候选选择与精配准 | ICP 步数上限 |
|---|---|---:|
| B | 票数前 5，鲁棒 ICP | 100 |
| C | 联合分前 5，鲁棒 ICP | 100 |
| D | C 加对称性感知多样性 | 100 |
| P / E | 联合分 / 多样性选 10，试探 3 步，按潜力选 4，鲁棒续跑 17 步 | 98 |
| F | E 的后 17 步加入外部深度约束 | 98 |
| O | 固定 C 前 5，全部 20 步加入外部深度约束 | 100 |
| S10 / G | 联合分前 10 / 全部 20，鲁棒 ICP | 200 / 400 |
| Z / ZD / Z20 | 将 C / D / G 的求解器替换为 Z-buffer | 100 / 100 / 400 |
| H / I | 将 E / F 的基础求解器替换为 Z-buffer | 98 |
| W | 全部 20 试探 3 步，选 2 续跑 17 步，Z-buffer | 94 |

所有排序及阈值仅使用观测输入。多样性分用对称等价变换下归一化球面位移近似，奖励为 1−exp(−0.5×(最近距离/0.2)²)。综合评分为 0.6×三维一致性＋0.2×掩码交并比＋0.1×深度一致性＋0.1×覆盖率。试探后的潜力为 S₃＋β×(S₃−S₀)。外部深度阈值从基础容差的 2 倍收紧至 0.5 倍。遮挡降权只作用于掩码外有深度证据且存在匹配的点。模型过于靠前时增加单边约束，其总权重有上限。缺测深度不提供该约束。

## 研究依据

- [Drost 等，CVPR 2010](https://doi.org/10.1109/CVPR.2010.5540108) 的点对特征方法是本轮粗配准的基础。候选密度交叉实验另计额外 PPF 代价。
- [Jamieson 与 Talwalkar，AISTATS 2016](https://proceedings.mlr.press/v51/jamieson16.html) 讨论把有限预算逐步集中在有希望的候选上。本实验借用分阶段淘汰的思路，10→4 和潜力评分为本实验设置，没有沿用其理论保证。
- [ZePHyR，2021](https://arxiv.org/abs/2104.13526) 用无序点差异对位姿候选评分。此处只研究预优化统计特征能否预测优化后的成功概率，没有复现其网络和训练协议。
- [BOP 评测说明](https://bop.felk.cvut.cz/tasks/) 与 [BOP 2020 论文](https://arxiv.org/abs/2009.07378) 介绍对称性和多指标多阈值评测。本实验只报告单个 MSSD 阈值下的实例命中率，不能直接换算为官方 AR 或排行榜成绩。

## 如何核对扩展结论

`audit/causes.csv` 在同一求解器内拆分无输出、全集无解、筛选丢失和终评分错误。G 和 Z20 在这个分解中只用来计算候选池上限。F、I 的更新方程发生了变化，不能沿用该上限。另见 `audit/thresholds.csv` 的 6 个误差阈值和 `audit/leave_one_scene_out.csv` 的单场景剔除敏感性。这里的单场景剔除仅改变统计样本，不重新训练。

`control/` 使用物体编号作为补充信息。已知物体在训练场景中累计哪种求解器命中更多，就在推理时选用哪一种。平局或没有数据时选训练集总体赢家，再平局时选鲁棒求解器。标为 held_out 的结果使用场景 4–12 拟合，16–20 评估。leave_scene_out 每轮用另外 16 个场景拟合，再评价被留出的场景。多个折之间共享训练数据，重采样区间按预测固定计算，未计入重新拟合的不确定性。此为观察到不同场景排序变化后追加的探索。staged_summary 表在执行试探前选 E 或 H、F 或 I，只消耗一个求解器的预算。

`transfer/` 单独研究扩大训练集后是否仍有排序损失。验证只用场景 13–15，测试限场景 16–20 的新增目标。成对排序以同一实例中一个正候选和一个负候选的特征差为样本，同时构造两种方向，实例等权。输入单个候选时仅使用分数的相对顺序。其 sigmoid 分数不具有校准概率的含义，Brier 列留空。增加数据和成对损失在此处构成联合变化，不能把与原模型的差值全部归于损失函数。

单次实时计时将共享点云预处理和 PPF 耗时加回各组。观察 `live/measurements.csv` 的 matched 与 same_hit 可以复核计算的 PPF 名次、回退阶段、MSSD 数值和命中状态。计时采用同一设备与轮换次序，缺少第二台硬件和多次独立重启测量。缓存中的历史时间受并发负载影响，未作为方法速度对比的依据。
