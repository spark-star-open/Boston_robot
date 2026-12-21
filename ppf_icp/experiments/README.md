# 什么时候应该相信 ICP？

这里比较 T-LESS PrimeSense 上的候选生成、可见面配准和候选验证。主实验处理已知类别和真值可见掩码下的单实例位姿，没有训练检测器。原有单帧 CLI 保持原样。

[查看研究结论与局限](RESULTS.md)　[单帧配准指南](../README.md)

离线交互报告保存在本地 `results/reliability/study/REPORT.html`，未随仓库发布。

## 读结果

先看本机 `results/reliability/study/primary/test/summary.csv` 和 `contrasts.csv`，再看 `icp.csv`、`k_summary.csv`、`groups.csv` 与 `scene_bootstrap.csv`。完整中间记录在同级上层的 `measurements.zip`，压缩包内路径相对于实验输出目录。历史回放单独保存在 `results/reliability/cases/`，使用先前 50 帧的原始候选和等权评分。各表单位为毫米、秒和 0–1 比例，带 pp 的列为百分点。

- `splits.json` 逐项列出场景、帧、标注索引和物体。开发集由场景 1–3 的 2、5、18、25 号物体各 25 例组成，其中包含两个已知案例。前 10 例为开发集的调试子集。测试集来自场景 4–15，20 个物体各 24 例。按场景与可见比例分层抽样，排除可见比例低于 0.1 的实例。场景独立，部分物体身份重叠。多个实例可来自同一图像。
- `dev_quality.csv` 中的 hit1、hit5、hit10、hit20 是前 K 项至少存在一个达标候选的实例数。best 是已返回候选中最优 MSSD 的中位数。spread 是帧内候选平移两两距离中位数的跨帧中位数，只衡量位置多样性。n 不同的行须分开解读。初轮 0.075 完整网格按 hit5 优先、再按平均截断归一化误差和耗时选择。后续 0.05 和 0.025 是补充实验。
- 物体直径来自 CAD 的 models_info。MSSD 取所有 CAD 顶点的最大对应距离，再对允许的对称变换取最小值。利用凸包加速，连续旋转步长 0.5°。T-LESS 的离散对称包含平移。成功条件严格为 MSSD 小于直径的 10%。这项自定义评估与 ADD(-S)、官方 BOP 综合分数和抓取成功率均有区别。
- 每个实例按票数最多缓存 20 项，使用 SVD 将候选的 3×3 块投影到最近的正旋转。所有新实验组都执行该处理。找不到候选时召回计为失败，MSSD、平移和选择损失中位数仅在有预测的实例上计算。0 内点和大误差的有限预测均保留。divergence 统计误差大于 10 倍直径的输出。平均截断损失使用 min(MSSD / d, 1)，无预测计 1。
- `predictions.csv` 的 oracle 仅用于误差分析。regret 为选中姿态与该组可选姿态最低 MSSD 之差。ICP 退化按同一粗候选配准后误差增加超过 0.000001 mm 计，分母为候选数。成对比较按同一实例计，统计区间用场景为单位重抽 10000 次，保留场景内所有实例。仅有 12 个测试场景，区间用于描述不确定性。
- A 为原始 PPF Top-1。B 在 A 上做完整 CAD 的 Open3D 点到面 ICP。C 从原始前 5 个精配准结果中按 Fitness 最大、RMSE 最小选择。D 换成均匀表面采样和新场景采样，保留原 ICP 和选法。E 换用动态可见面鲁棒 ICP，仍按 Fitness 选。F 对 E 的优化结果做联合评分。G 把优化前的姿态也纳入评分，相同分数优先保留精配准结果。
- A–C 采用已有 50 帧历史实验的 0.075 采样与 stride 4，区别于单帧 CLI 默认的 0.05。D–G 用同一比例、20000 个按三角面积抽样的模型点和面法向，场景取 stride 2 再按 2 mm 体素求均值。候选生成的场景采样与距离参数为 0.05 和 0.03，特征步长 0.05、角度分桶数 30。
- D→E 同时改变求解器、模型点数、迭代上限、可见性和鲁棒项。要单独比较可见性，请在同一选法下看 full、normal、zbuf、robust 四组，均为 4000 个模型样本、20 步上限、5 mm 关联距离。normal 逐步剔除背面，zbuf 增加点投影近似自遮挡，robust 再加 Tukey 核和 0.05 点到点约束。
- 联合评分由场景至模型近邻、掩码 IoU、深度一致性、有效像素覆盖率构成。四项归一化后用开发集搜索 84 组正权重和等权对照，同一组权重用于 F 和 G。优先最大化 F 与 G 的总命中数，再最小化截断损失。冻结文件含划分哈希，主实验权重为 0.6、0.2、0.1、0.1。验证器看不到参考位姿。
- 每个组的 median_s 是同一实例上各计算阶段耗时之和再取中位数，包含 PPF 匹配与该选法所需的配准及计分，联合组沿用计算 Fitness 的开销。未包含文件读取、一次性模型训练与标签评估。机器上有并行任务，不能据此推断实时性。训练耗时在 PPF 缓存中按物体记录。深度有效率以完整投影范围为分母，不等价于只在可见区域统计传感器丢点。

## 运行主实验

在 ppf_icp 目录中，用 Python 3.12 和 README 说明的数据目录执行。把输出设到新的本地目录，避免云盘频繁换入小文件。重复运行会直接复用已有记录。变动数据、实现、参数或环境后请更换输出目录。仅采集阶段的 --timeout 按单个物体、单个模型设置计秒。可设置 DEADLINE 为 Unix 秒数来限制批次。模型训练与测试阶段使用相同代码，训练只依赖 CAD。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,figures]'
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export TLESS_ROOT="$PWD/data/tless" RELIABILITY_OUT="$PWD/results/reproduction"
python -m pytest -q
python experiments/sampling.py
python experiments/acquire.py --split dev --steps 75 --radii 5 3 10 --timeout 1800
python experiments/acquire.py --split dev --steps mesh75 --timeout 2400
python experiments/diagnose.py --split dev
python experiments/acquire.py --split test --steps 75 --profile base --timeout 1800
python experiments/acquire.py --split test --steps mesh75 --profile 2vox --timeout 1800
for split in dev test; do
  python experiments/evaluate.py --split "$split" --kind native
  python experiments/evaluate.py --split "$split" --config mesh75-s2r5vox --kind native
  python experiments/evaluate.py --split "$split" --config mesh75-s2r5vox --kind visible --top 20
done
python experiments/report.py --lock "$RELIABILITY_OUT/primary/locked.json" --freeze mesh75-s2r5vox
for split in dev test; do
  python experiments/report.py --lock "$RELIABILITY_OUT/primary/locked.json" --split "$split"
  python experiments/robustness.py --split "$split"
  python experiments/validate.py --split "$split"
done
python experiments/diagnose.py --split test --configs 75-s4r5raw mesh75-s2r5vox
```

冻结步骤只读取开发集。在已有的输出目录恢复实验时跳过已完成的 --freeze。只想复算表格，可以把 measurements.zip 解压到一个新目录，将 RELIABILITY_OUT 指向它，运行 report.py 的 --split 和 robustness.py 的命令。验证原始 CAD 误差仍需数据集。

## 补充实验

```bash
python experiments/acquire.py --split dev --steps 50 mesh50 --timeout 2400 --workers 2
python experiments/acquire.py --split dev --steps 25 --objects 5 18 25 --profile 1raw,2raw,4raw --timeout 3600
python experiments/acquire.py --split dev --steps 25 --objects 2 --timeout 12000
python experiments/diagnose.py --split dev
python experiments/trajectory.py --split dev
python experiments/trajectory.py --split test
python experiments/stress.py
```

trajectory 采用同一批候选，设置 12、12、16 步的等预算对照。固定组用 5 mm，粗到细组依次用 0.18d、0.08d、0.035d。end 只选最终位姿，both 加入初始位姿，any 也允许中间结果。stress 在整个流程中分别使用原掩码、腐蚀 2 像素、膨胀 2 像素、右移 3 像素，以及随机丢弃 30% 深度样本的输入。人工扰动衡量敏感性，无法替代真实分割器验证。

历史案例只在本机原始 results/obj2_cad_icp_screen/scene1_coarser_ppf.json 可用时运行。需要可显示中文的字体、场景 1 RGB 图片和支持 H.264 的 OpenCV 编码器。保留原始文件，使用 `PYTHONPATH=src python experiments/cases.py --all-frames` 和 `PYTHONPATH=src python experiments/case_video.py`。这两个脚本使用独立的 --data 选项，默认 data/tless。

## 单帧推理

先设置上文的 Python 环境、PYTHONPATH 和 TLESS_ROOT。以下命令不读 scene_gt.json。输入为已知类别、深度图、相机参数和单通道二值掩码。第一次调用会离线训练一次 PPF。批量运行时复用 predict.Predictor(obj)，对每帧调用 predict(depth_mm, mask, K)。输出矩阵把 CAD 坐标映射到相机坐标，平移单位为 mm。没有候选时 choice 为空。调用者需要保证输入的物体与掩码相符。

```bash
python experiments/predict.py --object 2 --scene 1 --image 418 --mask-index 0
python experiments/predict.py --object 2 --scene 1 --image 1 --mask-index 0 --rule votes --mode robust --top 20
```

第一个命令采用探索性预筛选流程。先给至多 20 个粗位姿打分，精调得分最高的 5 个，再用同一组权重对这 5 个候选的优化前后位姿做选择。第二个命令改为直接处理前 20 个。要复现主实验 G，设置 --rule votes --top 5。--mode zbuf 关闭鲁棒核与点到点项。--mask-file 接受与深度图同尺寸的单通道 PNG，可替代 --mask-index。

## 复现扩展实验

从上述主实验输出目录开始。新目录只执行一次冻结步骤。请先完成上一节的 stress.py，再运行依赖这些结果的 repeat.py 与 shortlist_stress.py。历史和复核实验在各自的子目录缓存，避免同名图像或参数覆盖主实验。除特别注明外，补充实验沿用主实验的冻结权重。数据为 BOP19 的 T-LESS PrimeSense 子集，每场景 50 幅深度图。使用完整原始序列会改变样本划分，此时请使用压缩包内固定的 splits.json。

```bash
root="$RELIABILITY_OUT"
for split in dev test; do
  python experiments/trust.py --split "$split"
  python experiments/shortlist.py --split "$split"
done
python experiments/components.py
python experiments/penalties.py
python experiments/repeat.py --workers 3
python experiments/shortlist_stress.py --workers 7
RELIABILITY_OUT="$root/history" python experiments/revisit.py
python experiments/confirm.py
(
  export RELIABILITY_OUT="$root/confirm"
  python experiments/acquire.py --split test --steps 75 --profile base --timeout 1800
  python experiments/acquire.py --split test --steps mesh75 --profile 2vox --timeout 1800
  python experiments/evaluate.py --split test --kind native
  python experiments/evaluate.py --split test --config mesh75-s2r5vox --kind native
  python experiments/evaluate.py --split test --config mesh75-s2r5vox --kind visible --top 20
  python experiments/report.py --lock "$RELIABILITY_OUT/primary/locked.json" --split test
  python experiments/robustness.py --split test
  python experiments/validate.py --split test
  python experiments/trust.py --split test
  python experiments/penalties.py
  python experiments/shortlist.py
  python experiments/components.py
)
python experiments/early_exit.py --freeze
python experiments/early_exit.py --evaluate
python experiments/holdout.py
(
  export RELIABILITY_OUT="$root/holdout"
  python experiments/acquire.py --split test --steps mesh75 --profile 2vox --timeout 900
  python experiments/evaluate.py --split test --config mesh75-s2r5vox --kind visible --top 20
  python experiments/shortlist.py
  python experiments/validate_shortlist.py --step predict --workers 4
  python experiments/validate_shortlist.py --step verify
  python experiments/components.py
  python experiments/timing.py --workers 5
)
python experiments/slices.py
python experiments/overview.py
# 完成下文密度比较后再执行以下交叉核验
python experiments/check_tables.py
```

- confirm.py 在场景 16–20 各抽取 80 个可见比例至少 0.1 的实例，从父目录复制权重并记录原划分哈希。holdout.py 枚举前两份测试划分以外的图像，每张随机取一个合格实例，保留 304 张。两个脚本都不重新拟合参数。
- shortlist.py 比较按票数、按初始联合分、混合三种候选选择。混合时直接保留前一半票数名次，向下取整，余量按联合分补充。components.py 只改变预筛选用的评分项，最终评分始终固定。early_exit.py 使用开发集单独选择早停阈值，其选择规则见 early_exit/README.md。
- trust.py 计算每个候选单独发生退化时，评分下降是否能识别，以及最终回退的净效益。penalties.py 固定 Z-buffer 和求解器，分别加 Tukey 核、0.05 点到点约束、两项都加。每个非空实例的第一个候选还会重算原先的两个端点并检查数值一致。
- repeat.py 的 261211 基准复用 stress.py 的干净输入。另两种随机种子重新抽取 CAD 样本并重新训练匹配器。shortlist_stress.py 在完全相同的五种输入下重跑，并逐一核对原 Top-5 与 Top-20 的最终选择和位姿。扰动测量的法向量经过 float32 转换，干净输入的命中数与主实验一致。
- validate_shortlist.py 重新训练 PPF 并通过 predict.py 复算，独立推理过程不读真值姿态，在验证阶段才比较位姿、达标标记和编号。timing.py 同一物体只训练一次，每帧在三种策略间轮换六种调用顺序，分别实测从构造点云到输出位姿的时长，不含读盘、训练、误差评价。运行环境存在并发负载。
- REPORT.html 内嵌了绘图所需数值。链接按 results/reliability/study/ 旁边有 cases/ 和 measurements.zip 的目录结构设计。重建时若目录布局不同，交互表仍可使用。

## 复现采样密度比较

```bash
python experiments/acquire.py --split test --steps mesh75 --profile 1vox --timeout 1800
python experiments/acquire.py --split test --steps mesh50 --profile 1vox,2vox --workers 2 --timeout 3600
for config in mesh50-s2r5vox mesh50-s1r5vox mesh75-s1r5vox; do
  python experiments/evaluate.py --split test --config "$config" --kind visible --top 20
done
python experiments/diagnose.py --split test --configs 75-s4r5raw mesh75-s2r5vox mesh75-s1r5vox mesh50-s1r5vox mesh50-s2r5vox
python experiments/density.py
```

原 CAD 0.025 在物体 2 上触发了 12,000 秒超时。脚本会返回非零状态。保留其他物体已完成的记录，继续执行 diagnose.py。density/matched_dev.csv 仅比较公有的 75 例。density/summary.csv 中 mixed 表示在同一场景采样方式下，从两种模型步长分别取一半配额，不补足、不去重。两次匹配和两份初始化都计入时间。

## 归档与复核

measurements.zip 解压后顶层就是 RELIABILITY_OUT，主表位于 primary/test/，另两批位于 confirm/ 和 holdout/。保留初始运行和再次核验的 audit 文件。压缩包不重新分发 T-LESS 原始深度图或 CAD，使用现有数据目录即可。src 与 experiments 的新代码、测试和说明在项目中，结果目录由现有 Git 忽略规则排除。复现时不要在变化后的划分上复用旧缓存。
