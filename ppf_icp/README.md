# T-LESS：PPF + ICP 位姿估计实验

本项目为 BOP T-LESS 数据集搭建单帧三维位姿估计实验：读取 PrimeSense 深度图和相机内参，将深度图反投影为点云，用物体模型进行 PPF 粗配准，再用 ICP 精配准。所有点和位移均以 **毫米** 为单位；输出矩阵表示从模型坐标系到相机坐标系的变换。

## 目录

```text
ppf_icp/
├── data/tless/                 # 本机解压的数据，不纳入版本控制
│   ├── camera_primesense.json
│   ├── test_targets_bop19.json
│   ├── models_cad/             # CAD 模型
│   ├── models_reconst/         # 重建模型
│   ├── models_eval/            # BOP 评估用模型
│   └── test_primesense/        # RGB、深度、标注及掩码
├── src/ppf_icp/               # 数据、几何与配准模块
├── tests/                     # 自动化测试
├── results/                   # 本地实验输出，不纳入版本控制
└── pyproject.toml
```

[项目首页](../README.md) · [候选筛选实验](experiments/RESULTS.md) · [迭代预算](experiments/RESEARCH2.md) · [S7 实验](study3/README.md)

数据集不随仓库发布。在 `ppf_icp/` 目录下，将 `tless_base.zip` 解压到 `data/`，将 `tless_models.zip` 和 `tless_test_primesense_bop19.zip` 解压到 `data/tless/`。

## 环境

以下命令从仓库根目录开始。建议使用 Python 3.10–3.12。Open3D 和 OpenCV contrib 都有平台相关的二进制依赖，建议使用独立环境，避免与其他 OpenCV 包混装。

```bash
cd ppf_icp
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest
```

## 实验边界

场景中的多个物体、遮挡和桌面背景会影响配准，实际实验需要选择物体及合适的场景区域并调节采样、法线和距离参数。T-LESS 含对称物体，普通旋转误差不能完整反映位姿质量；BOP 官方评估需要按其规定导出结果并使用对应工具与对称性信息，本项目不把单次配准分数当作官方 BOP 指标。

查看数据集中的一个测试帧：

```bash
python -m ppf_icp --data data/tless inspect --scene 1 --image 1
```

运行单帧实验（场景 1、图像 1、物体 2；掩码索引 0 对应该图像标注列表中的第一个实例）：

```bash
python -m ppf_icp --data data/tless run \
  --scene 1 --image 1 --object 2 --mask-index 0 \
  --output results/scene1_image1_obj2.json
```

`--mask-index` 使用数据集提供的真值可见掩码，属于辅助配准实验；省略该参数则使用整幅深度图。输出包含模型到相机的 4×4 变换和 ICP 拟合指标。可用 `--model-type cad`、`reconst` 或 `eval` 切换模型，`--stride` 控制深度采样。PPF 候选及 ICP 参数可在 `src/ppf_icp/registration.py` 中调整；模型法线方向采用基于质心的启发式估计，对凹形物体可能不可靠。此骨架尚未包含检测器、全数据集批处理、对称性评估或官方 BOP 结果导出。

## 三维点云可视化

在有图形桌面的电脑上运行以下命令，会重新计算 PPF 和 ICP，不会覆盖已有结果文件：

```bash
# 在 ppf_icp/ 目录中运行
PYTHONPATH=src .venv/bin/python -m ppf_icp --data data/tless visualize \
  --scene 1 --image 1 --object 2 --mask-index 0
```

蓝色表示深度图生成的场景点云，橙色表示物体模型。三个窗口依次显示原始坐标、PPF 后和 ICP 后的状态：关闭当前窗口后打开下一个。鼠标拖动可旋转，滚轮可缩放。第一幅图的模型与场景使用各自原始坐标，可能相距很远，因此显示较小；后两幅图使用同一个 PPF 候选及其 ICP 结果。运行可能需要等待，终端会显示计算和窗口状态。`--mask-index 0` 使用真值掩码辅助选择目标；它不是自动分割结果。
