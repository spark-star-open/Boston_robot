YOLO 实例分割示例数据集

图片来自 PPT 内嵌的两张照片。多边形由 AI 根据图片目视描绘，属于近似标注，并非人工逐像素精标；请检查 previews 中的轮廓，必要时用标注工具调整。边界尽量排除投影。
类别：0 green_bean（绿色软糖）；1 black_block（黑色物体）。
bright 为训练图，dim 为验证图。各仅 1 张，数据量过小，仅可验证数据格式和运行流程，不可据此判断真实效果；这两张还在原 PPT 实验中出现过，不能作为独立最终测试集。

运行（在本目录打开终端）：
  pip install ultralytics
  yolo segment train model=yolov8n-seg.pt data=data.yaml epochs=30 imgsz=640 batch=1 workers=0

首次运行可能需要下载预训练权重。实际比较时请补充多张不同光照、角度的真实照片，先按拍摄场景划分训练、验证和完全未见过的测试集，再用统一测试集比较人工标注与原方法。
