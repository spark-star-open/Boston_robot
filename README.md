# Boston Robot · 机器人视觉与位姿估计

用一张桌面照片估计物体的中心和朝向，用围棋盘检验相机标定精度，用 T-LESS 深度图比较三维位姿的筛选方法。

[二维分割与抓取候选](track1/README.md) · [相机标定与投影](camera-geometry/README.md) · [三维位姿估计](ppf_icp/README.md) · [ICP 实验报告](ppf_icp/experiments/RESULTS.md)

| 桌面原图 | HSV 前景掩膜 | 主轴与夹爪候选 |
| :---: | :---: | :---: |
| ![浅色桌面上的绿色软糖和黑色橡皮](images/tabletop/light.jpg) | ![分割出的两个白色目标区域](docs/images/tabletop-mask.png) | ![两个物体的轮廓、主轴和夹爪位置](docs/images/tabletop-pose.jpg) |

图中绿色轮廓标出物体边界，蓝线表示长轴，红线表示平行夹爪候选。夹爪只经过图像平面筛查，实机抓取还需要深度、标定和碰撞检查。

## 复现上图

以下命令适用于 macOS 和 Linux，已用 Python 3.13 验证。样例照片随仓库提供，只需安装 NumPy 和 OpenCV。

```bash
git clone https://github.com/spark-star-open/Boston_robot.git
cd Boston_robot
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m track1 images/tabletop/light.jpg --mode hsv --min-area 900 --kernel-size 5 \
  --hsv-band 35 65 40 85 255 255 --hsv-band 0 0 0 179 255 118 \
  --output results/demo/pose.jpg --mask-output results/demo/mask.png \
  --json-output results/demo/poses.json
```

终端应显示 `Found 2 object(s)`。在 `results/demo/` 中打开 `pose.jpg` 查看标注，或读取 `poses.json` 中的 `pose.center` 和 `pose.angle_deg`。中心坐标以左上角为原点，主轴角从水平向右方向顺时针计算，范围为 0° 到 180°，不含 180°。

## 实验结果

### 两个相接的物体能分开吗？

在 7 张合成测试图的 17 个目标上，灰度分割保持 100 像素的最小面积阈值，开启 `--split-touching` 后，匹配数从 **14 增至 16**。两组窄接触物体都成功分开，遮挡样例仍有两个物体合并成一个。

[测试配置与逐项对比](benchmarks/README.md) · [HSV 与 YOLO 对照](color_object_experiment/README.md) · [YOLO 标注示例](yolo_manual_demo/README.txt)

### 围棋盘标定的误差有多大？

在 19 张横向照片上，每次用 8 个星位估计棋盘姿态，预测剩余 1 个星位。171 次预测的均方根误差为 **1.432 像素**。这组星位未覆盖画面最外侧 10% 的区域，无法据此判断图像边缘的畸变或三维定位精度。

[相机模型](camera-geometry/camera-model.md) · [立方体投影示例](camera-geometry/projection/cube_projection.png) · [逐点验证记录](camera-geometry/calibration/go-validation-landscape.json)

### 最多能精配准 5 个候选时，应该选哪几个？

在 T-LESS 的 304 张留出图上，先给点对特征（PPF）生成的候选位姿评分，再选出最多 5 个交给迭代最近点算法（ICP）精配准。与直接按票数筛选相比，**多了 34 个达标实例**，单图中位耗时增加了 74 毫秒。

| 筛选方法 | 达标实例 | 单图中位耗时 |
| --- | ---: | ---: |
| 按 PPF 票数选 5 个 | 163 / 304 | 0.629 秒 |
| 按初始位姿评分选 5 个 | 197 / 304 | 0.703 秒 |
| 按 PPF 票数选 20 个 | 210 / 304 | 1.310 秒 |

实验使用已知物体类别、真值可见掩膜和深度图。考虑模型对称性后的最大表面距离（MSSD）小于物体直径的 10% 计为达标。计时复用已训练的模型，不含读盘时间。

[候选筛选与误差分析](ppf_icp/experiments/RESULTS.md) · [迭代预算实验](ppf_icp/experiments/RESEARCH2.md) · [S7 与收敛预测](ppf_icp/study3/README.md)

## 环境与测试

| 模块 | 运行环境 | 测试命令 |
| --- | --- | --- |
| [Track 1](track1/README.md) | 根目录环境，YOLO 另装 [可选依赖](requirements-yolo.txt) | `python -m unittest discover -s tests` |
| [相机几何](camera-geometry/README.md) | 可复用根目录环境 | `(cd camera-geometry && python -m unittest discover -s tests)` |
| [PPF + ICP](ppf_icp/README.md) | 在 `ppf_icp/` 使用独立的 Python 3.10–3.12 环境并安装测试依赖 | 在该目录运行 `PYTHONPATH=src python -m pytest tests` |

三维实验需要另行准备 T-LESS 数据。研究脚本引用的本地测量归档和 `results/` 输出未随仓库发布。各实验的输入要求见[复现说明](ppf_icp/experiments/README.md)。
