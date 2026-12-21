# Track 1｜桌面物体分割与二维位姿估计

从单张桌面照片中找出各个物体，估计掩膜中心和主轴，再画出平行夹爪候选。对应第一讲第 45 页的位姿估计、HSV 对比和 YOLO 分割练习。原入口 `python pose_estimation.py` 仍可运行，也可使用 `python -m track1`。

[返回项目首页](../README.md) · [查看验证与改进](benchmarks/README.md)

验证记录涵盖调参集和测试集的划分、相接物体、小物体、类别评分及夹爪筛查。

## 目录

```text
pose_estimation.py           原入口，转发给 track1
track1/
  cli.py                     参数验证和流程入口
  segmentation.py            灰度、HSV、YOLO 实例分割及可选细化
  pose.py                    PCA、夹爪几何和图像标注
  grasp_check.py             对向接触、边界和邻物二维筛查
  pipeline.py                分割结果与显示流程
  outputs.py                 标注图、掩膜和 JSON 导出
  evaluation.py              按实例匹配掩膜并报告误差
  benchmark_fixtures.py       生成受控测试场景及参考掩膜
  benchmark.py                使用固定配置评估数据集拆分
  coco_smoke.py               用公开标注照片验证 YOLO 类别评分
  benchmarks/                实验配置、复现方法和结果
  images/                    三张生成的单支黑笔图片
    tabletop/                两张旧实验桌面照片和半自动参考掩膜
  examples/                  彩色物体实验与 YOLO 标注示例
  tests/                     分割、几何、评估及命令行回归测试
results/                     本次实验的产物及本地运行输出
yolo11n-seg.pt               首次运行下载的权重，按需生成
```

桌面照片和参考掩膜来自同一课程项目早期的 `Boston_robot/legacy/data/`，已复制到仓库的 `track1/images/tabletop/` 目录。`light.jpg` 和 `dark.jpg` 各有一个绿色目标和一个黑色目标。部分参考轮廓包含阴影，光照和拍摄构图也同时变化。三张 `generated_*.png` 是生成图，用于检查流程在不同视角的表现，没有人工像素标注。

## 安装与运行

以下命令均在仓库根目录 `Boston_robot/` 执行。本次验证使用 Python 3.13。基础模式只依赖 NumPy 和 OpenCV，YOLO 额外安装 Ultralytics 和 PyTorch。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m track1 --help

# 跑 YOLO 时安装这一份
python -m pip install -r requirements-yolo.txt
```

### 方向一｜灰度阈值

`dark` 选择灰度小于等于阈值的像素，适合浅背景上的深色物体。`light` 选择高于阈值的像素，适合深背景上的浅色物体。通过开闭运算清理孤立噪点和小缝隙，再用八连通域区分物体。`--min-area` 指清理后允许保留的最少前景像素数，`--kernel-size 1` 关闭形态学清理。相接的前景可能合并为一个实例。

灰度和 HSV 均可加 `--split-touching`。分割器尝试按前景内部间距较大的区域拆开弱相接的连通块。种子不明确、拆出的子块不连通或太小时会保留原块。宽边贴合、重度遮挡等场景仍可能合并或分裂成错误实例。

```bash
python -m track1 track1/images/generated_top.png --mode dark --threshold 128 \
  --output results/pen/gray.png --mask-output results/pen/gray_union.png \
  --json-output results/pen/gray.json --instances-dir results/pen/instances
```

### 方向二｜HSV 颜色分割

OpenCV 的 H 为 0–179，S 和 V 为 0–255。可以用一对 `--hsv-lower`、`--hsv-upper` 选择一种颜色，也可以用多个 `--hsv-band` 取并集。每个 band 先写下界 H、S、V，再写上界。如果 H 下界大于上界，范围跨过 179/0，适合红色。低饱和或很暗的物体主要依赖 V，过宽的 V 区间也会选中阴影。

```bash
python -m track1 track1/images/tabletop/light.jpg --mode hsv --min-area 900 --kernel-size 5 \
  --hsv-band 35 65 40 85 255 255 --hsv-band 0 0 0 179 255 118 \
  --output results/light/hsv.png --mask-output results/light/hsv_union.png \
  --json-output results/light/hsv.json --instances-dir results/light/instances
```

### 方向三｜YOLO 实例分割

默认使用官方 COCO 预训练 `yolo11n-seg.pt`。首次运行可能联网下载，也可通过 `--model /path/to/weights.pt` 指定可信的本地分割权重。每个预测保留单独掩膜、类别 ID、类别名和置信度。`--classes` 接受模型的类别编号，`--conf` 是最低置信度，`--device cpu` 可在没有 GPU 的机器上复现。模型类别会影响覆盖范围，普通黑笔和软糖等物体可能漏检或被标成其他类别。 [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) · [预测参数与返回结构](https://docs.ultralytics.com/modes/predict/)

```bash
python -m track1 track1/images/generated_top.png --mode yolo --device cpu \
  --output results/pen/yolo.png --mask-output results/pen/yolo_union.png \
  --json-output results/pen/yolo.json --instances-dir results/pen/instances
```

可在同一命令加 `--refine dark --threshold 128` 或 `--refine hsv` 加颜色范围。细化只筛选已存在的 YOLO 掩膜内的像素。当剩余面积不足、保留比例低于 `--min-retained` 或轮廓被切碎时会保留原掩膜。若模型没找到目标，应该直接比较灰度或 HSV 路径的结果。

## 读输出

- 标注图用绿色勾画轮廓、蓝色标记长轴、黄色标记短轴、白色标记中心、红色标记夹爪。标号与 JSON 的实例 ID 对应，YOLO 标注还显示模型类别和置信度。
- `--mask-output` 导出所有已接受实例的合并掩膜。`--instances-dir` 导出单独的无损 PNG，保留填补小孔后仍存在的孔洞和 YOLO 实例之间的重叠。
- JSON 中的 `pose.center` 使用 `[x, y]` 像素坐标，原点是读入图像的左上角，x 向右、y 向下。`pose.angle_deg` 是从 +x 顺时针量的长轴角，范围 `[0, 180)`。PCA 用掩膜内所有前景点，长轴的 `θ` 和 `θ+180°` 等价。
- PCA 两个特征值接近时，JSON 保留中心，角度和夹爪为 `null`。`--min-anisotropy` 默认为 1.2。只有一个像素时整项位姿为 `null`。夹爪 `opening_px` 为短轴投影宽度加两侧预留量，可用 `--padding` 和 `--finger-length` 调整绘图几何。
- `grasp_check` 记录两侧接触和二维筛查结果。通过后才输出 `grasp` 和绘制红色夹爪。`--finger-thickness` 默认 3 像素，可调整手指投影厚度。倾斜图的像素角度和距离会受投影影响。机器人执行需要标定、深度或平面映射、夹具尺寸及碰撞验证。

## 复现实验与评估

同一张图以三种方法生成 JSON 和实例掩膜，再对同一份参考标注计算指标。命令中的 HSV 色段来自现有桌面样例，两张照片使用同一组参数。

```bash
for scene in light dark; do
  image="track1/images/tabletop/$scene.jpg"
  out="results/tabletop/$scene"
  python -m track1 "$image" --mode dark --threshold 128 --min-area 900 --kernel-size 5 \
    --output "$out/gray.png" --mask-output "$out/gray_union.png" \
    --json-output "$out/gray.json" --instances-dir "$out/instances"
  python -m track1 "$image" --mode hsv --min-area 900 --kernel-size 5 \
    --hsv-band 35 65 40 85 255 255 --hsv-band 0 0 0 179 255 118 \
    --output "$out/hsv.png" --mask-output "$out/hsv_union.png" \
    --json-output "$out/hsv.json" --instances-dir "$out/instances"
  python -m track1 "$image" --mode yolo --device cpu --min-area 900 \
    --output "$out/yolo.png" --mask-output "$out/yolo_union.png" \
    --json-output "$out/yolo.json" --instances-dir "$out/instances"
  for method in gray hsv yolo; do
    python -m track1.evaluation "track1/images/tabletop/ground_truth/$scene.json" "$out/$method.json" \
      --iou-threshold 0.5 > "$out/${method}_metrics.json"
  done
done
```

IoU 为掩膜交集像素数除以并集像素数。评估按 IoU 门槛做一对一的几何匹配，统计匹配、额外预测和漏检数。匹配只看掩膜重合程度，YOLO 类别是否正确需单独核查。均值只在成功匹配的实例上计算，角度误差取模 180° 后的最短差，欠缺角度的实例不参与角度均值。评估 JSON 还记录了中心和角度分别用了几个样本。平均 IoU 应与召回率一起看，漏检较多时，已匹配实例的高 IoU 只能说明它们的轮廓接近参考。

自己的标注可以按 `track1/images/tabletop/ground_truth/light.json` 写。填写原图像素宽高，每个物体保存一张与原图同尺寸的 0/255 PNG，并填写相对 JSON 文件的 `mask_path`。评估端会为未提供 `pose` 的参考实例从掩膜估计参考中心和角度。有可信类别时可另填 `category`，评估 JSON 会给出轮廓匹配后的类别结果、漏检和未匹配预测。颜色备注留在 `label`。

### 本次实测

桌面照片每张各有两个参考实例。以下结果使用相同照片、IoU ≥ 0.50 和 900 像素最小面积。

| 照片 | 方法 | 匹配 | 额外预测 | 漏检 | 匹配平均 IoU | 中心误差均值 | 角度误差均值 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 亮 | 灰度 | 2 | 0 | 0 | 0.769 | 14.87 px | 6.19° |
| 亮 | HSV | 2 | 0 | 0 | 0.867 | 9.49 px | 2.96° |
| 亮 | YOLO | 1 | 0 | 1 | 0.782 | 14.41 px | 6.70° |
| 暗 | 灰度 | 2 | 3 | 0 | 0.836 | 11.12 px | 0.82° |
| 暗 | HSV | 2 | 0 | 0 | 0.862 | 7.15 px | 1.83° |
| 暗 | YOLO | 1 | 0 | 1 | 0.857 | 5.89 px | 1.14° |

- 暗图的三个灰度额外预测面积均小于 4,000 像素。在这两张照片上只把灰度的 `--min-area` 改为 `4000`，两张均保留两个目标，暗图的三个背景区域被过滤。换成更小的真实目标时，这个阈值也可能把目标过滤掉。
- YOLO 两张都只分出了绿色物体，模型类别均显示为 `frisbee`。启用 `--refine hsv` 后，暗图唯一匹配的 IoU 由 0.857 升至 0.865，亮图由 0.782 降至 0.763，两张仍各漏掉一个物体。开启细化能否改善轮廓取决于阈值和光照。
- 三张生成黑笔图中，灰度和 HSV 都各保留一个目标，测得的轴角差不超过 0.01°。YOLO 也各生成一个掩膜，类别分别误判为 `airplane`（top）和 `knife`（tilt20、tilt40）。这些图缺少人工参考掩膜，不能据此估计轮廓或轴角的绝对误差。
- 另用 Ultralytics 随包提供的 `bus.jpg` 在 CPU 跑通真实模型，得到 6 个实例。加 `--classes 5` 后只保留一个 `bus`。标注图、实例 PNG 和原始评估 JSON 见本机 `results/tabletop/`、`results/pen/` 和 `results/smoke/`。

## 回归测试

```bash
python -m unittest discover -s track1/tests -v
```

在 OpenCV 4.14 下，60 项测试全部通过，包括从其他目录加载基准配置和样例照片的回归测试。此前的 59 项测试也在 OpenCV 5.0 下通过。Ruff 和 ty 检查通过。YOLO 实测环境为 Python 3.13、OpenCV 4.14.0、NumPy 2.5.5、Ultralytics 8.4.216、PyTorch 2.15.0，使用官方 YOLO11n 分割权重和 CPU。
