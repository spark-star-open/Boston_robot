# Track 1 验证与改进

本轮将两张旧桌面照保留在调参集。它们的构图和亮度都不同，半自动参考掩膜也包含部分阴影。固定机位和物体后的新实拍目前缺少原始素材，受控测试用程序生成的图像验证代码，另用公开的带标注照片验证 YOLO 类别评分流程。

## 固定配置后跑测试

从仓库根目录运行以下命令。若本地场景清单仍引用旧的 `images/` 路径，请先用下方命令重新生成清单。

```bash
source .venv/bin/activate
python -m track1.benchmark_fixtures --output-dir results/track1_v2/fixtures
python -m track1.benchmark results/track1_v2/fixtures/scenes.json --split tune
profile_hash=$(python -c 'import json; print(json.load(open("results/track1_v2/benchmark/tune/summary.json"))["profiles_sha256"])')
python -m track1.benchmark results/track1_v2/fixtures/scenes.json --split test \
  --expect-profiles-sha256 "$profile_hash"
```

`profiles.json` 声明六套预设。两种方法各有 900 像素基线、100 像素低阈值，以及 100 像素加 `--split-touching` 三组。其他分割参数在同一方法内固定，便于单独比较面积和拆分的效果。每次运行的 `summary.json` 记录完整参数、配置文件 SHA-256、场景分组、输入 SHA-256 和每张图的评估报告路径。冻结配置的哈希不一致时，测试运行会报错。匹配门槛默认为 IoU 0.50。

亮暗配对使用相同物体位置和参考掩膜，仅改变光照渲染。小物体场景比较面积筛选。相接和遮挡场景使用独立参考实例，一张掩膜只标出该物体在画面中可见的像素。遮挡目标的参考轴角可以直接标注，用于度量只看到部分轮廓时的方向误差。

## 接入新实拍

1. 固定相机、桌面、物体位置和曝光设置，单独改变照明。同一布置的亮暗照写成相同 `group`。小物体、相接和遮挡各拍一组，避免从同一拍摄序列抽帧分到两边。
2. 沿可见物体边界制作与图像等大的单通道 PNG。背景和投下的阴影为 0，物体可见区域为 255。挡住的区域留在前景物体的掩膜；类别已知时填写 `category`。每场景的参考 JSON 参照 `track1/images/tabletop/ground_truth/light.json`。
3. 以现有 `scenes.json` 为例添加条目，`id` 写唯一文件名式标识，`group` 写拍摄布置标识，`split` 填 `tune` 或 `test`，另外填写 `condition`、`image` 和 `ground_truth`。两个路径可以相对于场景清单。程序拒绝跨集重复的 `group` 和内容完全相同的图像，裁剪或重编码的衍生图仍须人为归到同组。
4. 只用 `tune` 调整面积和色段。记录冻结配置的 SHA-256，再运行 `test`。按场景核对漏检、额外预测、匹配 IoU 和轴角误差。IoU 和角度均值只统计有对应数值的匹配目标。

## 灰度和 HSV 实测

以下为 7 张受控图、17 个参考实例的测试集汇总。每种方法的角度样本数等于该组匹配数。

| 方法 | 匹配 | 额外预测 | 漏检 | 匹配平均 IoU | 平均轴角误差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 灰度，900 px | 11 | 0 | 6 | 0.869 | 5.93° |
| 灰度，100 px | 14 | 0 | 3 | 0.890 | 4.92° |
| 灰度，100 px + 拆分 | 16 | 0 | 1 | 0.959 | 4.31° |
| HSV，900 px | 11 | 0 | 6 | 0.870 | 5.92° |
| HSV，100 px | 13 | 0 | 4 | 0.883 | 5.25° |
| HSV，100 px + 拆分 | 15 | 0 | 2 | 0.957 | 4.56° |

- **照明**。固定几何亮图上，两种方法的平均 IoU 均为 0.99984。亮度乘 0.65 后，灰度为 0.99244，HSV 为 0.99984。两种方法都找到了两个目标，这组受控对照只能说明该次光照变化对轮廓的影响。
- **小物体**。测试图包含三个原始面积约 158、378、706 像素的小实例。900 像素只保留了大目标。降到 100 像素后，灰度匹配 4/4，HSV 匹配 3/4，其中一个近灰目标超出固定 V 色段。在旧暗光照片上，降低面积阈值使灰度额外预测从 3 增至 9，HSV 从 0 增至 3。
- **相接与遮挡**。同色和异色的两组窄接触中，两种方法都从每组匹配 1/2 提升到 2/2。这两组的平均 IoU 从 0.519 到 0.982。遮挡场景的两个目标在四种小物体配置下仍合并，匹配 1/2，已匹配实例轴角误差约 64.87°。

逐图指标见 `results/track1_v2/benchmark/test/summary.json` 和 `results/track1_v2/benchmark/tune/summary.json`。查看 `test/touching_same_color/gray_small.png` 和 `test/touching_same_color/gray_split.png` 可对照面积阈值相同的两种掩膜结果。

## 轮廓与类别

`track1.evaluation` 先按掩膜 IoU 做一对一几何匹配。再用真值 `category` 和预测 `label` 报告 `correct`、`wrong`、`missing_prediction_label` 或 `unlabeled_ground_truth`。`conditional_accuracy` 只统计既有类别真值又有预测标签的已匹配目标。报告中的 `unmatched_ground_truth` 和 `unmatched_predictions` 继续单列，因此类别错标、模型漏检和额外预测可以区分。

原桌面照片的类别根据课程配套教程标注为软糖和橡皮。在两张图上，软糖轮廓均与参考匹配，IoU 分别为 0.782 和 0.857，类别均误作 `frisbee`。两张图的橡皮均漏检。灰度和 HSV 没有输出类别，几何匹配数照常统计。

另用 Ultralytics 提供的 COCO8-Seg 四张验证目录照片走完整个评分流程。CPU 上得到 10 个几何匹配、5 个额外预测、7 个漏检，10 个匹配的类别都正确。编号 `000000000042` 的狗轮廓 IoU 约 0.921，类别为 `dog`。这四张照片来自 COCO train2017 子集，这里的结果用于核验评分流程。 [COCO8-Seg 数据集](https://docs.ultralytics.com/datasets/segment/coco8-seg/)

```bash
mkdir -p results/track1_v2/coco
curl -4 -fL https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8-seg.zip \
  -o results/track1_v2/coco/coco8-seg.zip
unzip -oq results/track1_v2/coco/coco8-seg.zip -d results/track1_v2/coco
python -m track1.coco_smoke results/track1_v2/coco/coco8-seg
```

真实桌面和公开照片的评估文件分别保存在 `results/track1_v2/tabletop_yolo/` 和 `results/track1_v2/coco/scoring/`。

## 夹爪检查

运行 `python -m track1 ... --finger-length 30 --finger-thickness 3 --padding 10` 可指定图像平面几何。`grasp_check.contacts` 保留估计的对向接触点，`feasible` 和 `reasons` 记录筛查结果。筛查使用当前帧检测到的邻物掩膜。框外、被遮挡或漏检物体会限制可行性判断，两指之间的连接线表示开口示意。输出可用于视觉调试和复核，实机验证还需三维标定和碰撞检查。

每个实例检查一个固定的 PCA 候选。程序沿中心闭合线找两侧轮廓，用有限长度和厚度的矩形手指检查从张开到接触的扫掠区域，并检查目标自身是否有突出部分先接触手指。近对称轮廓缺少可靠轴角时只保留中心。任何筛查拒绝都保留位姿和掩膜，`grasp` 写为 `null`。`border_clutter` 的三个目标都成功匹配，其中一个因越界拒绝，另外两个因邻物碰撞拒绝。
