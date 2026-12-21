# 彩色物体识别实验

三张图片由 AI 生成，模拟桌面照片，不是真实相机采集。实验使用同一批图测试 HSV 颜色阈值与预训练 YOLO 实例分割；未训练或微调模型。

- images/：原图 scene_01–03。
- hsv/：HSV 输出图、`results.json` 和 `color_pose.py`；中心和方向是图像平面位置与主轴，非三维姿态。
- yolo/：YOLO 分割结果图、`detections.json` 和 `run_yolo.py`。
- yolo11n-seg.pt：本次使用的预训练权重。YOLO11n-seg 不同于原 PPT 的 YOLOv8n-seg，推理阈值也不同，不应直接比较数值。

## 复现

安装 Python 依赖：`python3 -m pip install ultralytics opencv-python numpy`。在此目录运行：

```
python3 hsv/color_pose.py
python3 yolo/run_yolo.py
```

YOLO 使用 Ultralytics 8.4.216、CPU、置信度阈值 0.25、图像尺寸 640；环境或版本不同可能有差异。图像被 AI 生成时构图、物品及光照同时变化，不能把结果差异单独归因于光照。

## 观察

颜色法在图 1、2、3 输出 4、5、5 个轮廓；图 2 中杯子部分分离且阴影被误检，图 3 中青柠和苹果出现分裂或误检。它只识别颜色区域，不判断物体语义。YOLO 在图 2 识别出苹果、香蕉和杯子，但图 1、3 的青柠被标成 orange；图 3 苹果出现 apple 与 orange 的重复预测。颜色与位置可以发生误差，圆形物体的方向不稳定。置信度不是准确率。

没有人工真值，未计算准确率、IoU 或对真实拍摄场景的泛化能力。
