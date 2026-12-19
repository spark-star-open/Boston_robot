# Camera Geometry（相机几何）

本项目完成课件中 Track 1、2、3 共用的相机模型学习、相机标定和立方体投影练习。阅读 [相机模型速览](camera-model.md)，然后运行下面的示例。真实相机的内参需要用你的相机和照片标定后才能得到。

## 安装与运行位置

在终端进入本文件夹。建议使用 Python 3 和独立虚拟环境：

```bash
cd '/Users/spark/Documents/ChatGPT/boston robot/camera-geometry'
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

以下命令都在 `camera-geometry` 文件夹下运行。相机采集需要桌面环境、摄像头权限和支持窗口显示的 OpenCV。

## 检查已有照片

可以先对照片做快速清点和棋盘格检测（把路径换成自己的）：

```bash
python calibration/audit_images.py --images '/Users/spark/Downloads/微信图片_20261122225454_28*_124.jpg' \
  --output calibration/photo-audit.json
```

这批 31 张照片均可读取；OpenCV 按图像方向解码后，19 张为 4096×3072，12 张为 3072×4096。程序在缩小后的预览图里未检测到 9×6 黑白交替棋盘格。快速检查的未检出本身不是最终证明，但照片中的目标确实是围棋盘的线网，与 `calibrate.py` 的黑白交替棋盘格检测器不同，不能直接把它们送入当前标定命令并期望得到有效结果。报告记录每张照片的路径、解码尺寸及检测结果；它引用原图，不复制图片。

围棋盘可作为另一种平面标定目标，但需可靠识别线交点、建立对应关系，确认水平和垂直格距，并获得足够多不同倾角的视图；它不能直接当作黑白棋盘格。标定前应确认照片来自同一相机和镜头设置、无不一致的裁剪或缩放，同一批次的分辨率和方向也应一致。均匀缩放或旋转后的照片只有在坐标、相机参数及畸变模型都一致转换后才能合并；不要只修改文件尺寸就当成同一批数据。

### 检查围棋盘照片的星位

`detect_go_board.py` 针对这组完整的 19 路围棋盘，尝试识别棋盘上的 9 个黑色星位并生成标记图：

```bash
python calibration/detect_go_board.py --images '/Users/spark/Downloads/微信图片_20261122225454_28*_124.jpg' \
  --output-dir calibration/go-detections
```

结果保存在 `calibration/go-detections/`，`report.json` 给出原始照片中的候选坐标。每张标记图都应人工检查红圈是否落在星位中心；检测成功仅表示找到候选点，不能保证准确或适用于遮挡、局部棋盘、其他棋盘。当前检测使用缩小后的图像和阈值，坐标未经精度验证。星位报告可以供下方围棋盘标定使用；围棋盘投影使用 `--estimate-go-pose`，黑白棋盘格使用 `--estimate-pose`。

### 使用围棋盘照片进行标定

确认每张图中的九个红圈都落在星位中心后，运行：

```bash
python calibration/calibrate_go_board.py \
  --report calibration/go-detections/report.json --width 4096 --height 3072 \
  --x-spacing-mm 22 --y-spacing-mm 23.7 --axis-orientation horizontal-x \
  --output calibration/go-camera-landscape.json
```

这里横向格距为 22 mm、纵向格距为 23.7 mm。相邻星位相距 6 格，因此水平相邻星位相距 132 mm，竖直相邻星位相距 142.2 mm。**`horizontal-x` 假定每张被选照片中，图像上星位横行对应实体棋盘的 22 mm 轴**。如果某张图棋盘相对相机转了 90 度，使横行对应 23.7 mm 轴，就不能和上述照片按同一个选项混合；应单独分组并使用 `horizontal-y`。请核对真实方向，星位的对称外观本身无法确定 22 mm 轴。所有照片也须来自同一镜头设置且无不一致裁剪或缩放。

程序只使用指定解码尺寸的照片，并在输出中记录跳过的照片。上述命令使用了 19 张 4096×3072 的照片、跳过 12 张其他尺寸的照片；结果的整体重投影 RMS 约为 0.838 像素。以交错照片拆分做试验时，两个训练集的 fx 分别约为 2656 和 2893 像素，保留视图误差分别约为 0.77 和 0.96 像素（每张保留图用其星位估计姿态）；这表明尽管重投影误差较小，参数稳定性仍需验证。上述结果仅适用于假定的棋盘方向和照片处理方式，不应直接作为精确的真实相机参数。物体坐标原点是图中第一个检测到的星位，平移单位为毫米；它不一定对应实体棋盘固定的某一个角。

可对棋盘点进行留出验证：

```bash
python calibration/validate_go_board.py \
  --report calibration/go-detections/report.json --width 4096 --height 3072 \
  --x-spacing-mm 22 --y-spacing-mm 23.7 --axis-orientation horizontal-x \
  --output calibration/go-validation-landscape.json
```

程序交错分成两组，用一组照片估计相机内参，在另一组每张照片上依次用八个星位估计姿态、预测第九个星位。19 张照片共 171 次留点预测的 RMS 是 **1.432 像素**；验证报告保存了每个预测误差和每组参数。保留图的其他八个星位仍参与该图的姿态估计，预测误差也依赖相同检测器，因此它不是独立的真实位置或三维精度测量。两组照片可能相似；19 张照片的 171 个星位都没有落在图像最外侧 10% 区域，边缘畸变仍需额外验证。其他尺寸的 12 张照片未纳入这一组评估。

另外，对 12 张 3072×4096 的照片单独运行相同的留出验证：

```bash
python calibration/validate_go_board.py \
  --report calibration/go-detections/report.json --width 3072 --height 4096 \
  --x-spacing-mm 22 --y-spacing-mm 23.7 --axis-orientation horizontal-x \
  --output calibration/go-validation-portrait.json
```

这组共 108 次留点预测，RMS 为 **2.602 像素**。同样假设图像中星位横行对应实体棋盘的 22 mm 轴；两组照片分别标定、验证，不能只根据这两个误差判断真实三维精度或误差差异的原因。

可以用目前的**初步参数**查看去畸变效果：

```bash
python calibration/undistort.py --calibration calibration/go-camera-landscape.json \
  --image '/Users/spark/Downloads/微信图片_20261122225454_2811_124.jpg' \
  --output calibration/go-undistorted-2811.jpg \
  --output-calibration calibration/go-undistorted-camera.json
```

检查直线是否自然，并用不同照片、不同图像区域验证；重投影误差和视觉上平直都不能单独证明相机内参准确。

## 1. 运行立方体投影示例

```bash
python projection/project_cube.py
```

打开生成的 `projection/cube_projection.png`：左侧是三维立方体示意，右侧是相机二维投影。程序使用边长为 2、以世界原点为中心的立方体；`fx = fy = 800`，主点 `(320, 240)`，图像尺寸 640×480。它输出八个顶点的像素坐标。

程序采用 OpenCV 坐标约定：相机前方为正 Z，默认 `R = I`、`t = (0, 0, 5)`，即立方体中心在相机前方 5 个单位。课件中的 `t = (0, 0, -5)` 涉及不同方向或变换约定，不能直接当作 OpenCV 的世界到相机平移使用。使用投影公式前需要统一坐标系。

## 2. 拍摄棋盘格并标定相机

1. 打开并打印 `calibration/chessboard.png`，保持平整。它有 **9×6 个内部角点**（10×7 个黑白格），周围有白边。测量每个方格的实际边长；打印大小不影响内参，但物理尺寸会决定标定时平移量的单位。
2. 启动相机，按空格保存，按 `q` 或 Esc 退出：

   ```bash
   python calibration/calibrate.py capture
   ```

   拍摄 10–20 张清晰图片，改变棋盘位置、角度和距离，覆盖画面边缘；每张图片应完整显示棋盘格且分辨率一致。默认使用 0 号相机，可用 `--camera 1` 切换。如果已有照片，也可放入 `calibration/images/`。
3. 运行标定。下面以每格 25 毫米为例，改成实际测量值：

   ```bash
   python calibration/calibrate.py calibrate --square-size 25
   ```

   输出为 `calibration/camera.json`，包含相机矩阵、畸变系数、图像尺寸、每张照片的重投影误差以及棋盘相对于相机的旋转向量和平移向量。平移量使用 `--square-size` 相同的单位；它只对应那张标定照片，不能直接用于另一张照片。程序会跳过无法识别棋盘格的图片，至少需要 3 张有效图片；更多不同角度通常更可靠。检查输出的重投影误差和每张照片的误差，删除模糊或误差明显偏大的照片后重新标定。重投影误差小并不单独证明真实画面叠加准确。

如需其他棋盘格尺寸，可以用 `python calibration/calibrate.py pattern --cols 9 --rows 6 --output calibration/chessboard.png` 生成，并在标定时使用相同的 `--cols` 和 `--rows`。参数指内部角点数，不是方格数。

## 3. 使用标定参数投影

```bash
python projection/project_cube.py --calibration calibration/camera.json --output projection/calibrated_cube.png
```

要叠加到一张照片，使用与标定相同分辨率的图像并指定立方体相对相机的已知姿态，例如：

```bash
python projection/project_cube.py --calibration calibration/camera.json --image photo.jpg \
  --translation 0 0 5 --rotation 0 0 0 --output projection/overlay.png
```

也可以让程序在黑白棋盘格照片中自动估计姿态，把立方体放在棋盘平面上：

```bash
python projection/project_cube.py --calibration calibration/camera.json --image board-photo.jpg \
  --estimate-pose --output projection/board_cube.png
```

该模式要求照片和标定使用同一黑白棋盘格，并读取 JSON 内的角点数量与方格边长；需要时可通过 `--cols`、`--rows`、`--square-size` 覆盖，`--cube-size` 设置立方体边长，默认一个方格。检测到的第一个内角点作为原点，立方体延伸至棋盘可见面的外侧。对称棋盘的原点和轴方向可能因照片和检测顺序翻转，因此不保证跨照片始终固定在实体棋盘的同一个角落。`--estimate-pose` 使用检测得到的姿态，不使用手动 `--rotation` 和 `--translation`。围棋盘照片目前不能用于此模式。

`--translation X Y Z` 是世界原点在相机坐标中的位置；`--rotation RX RY RZ` 是以弧度表示的 Rodrigues 旋转向量。立方体边长和位置必须采用同一长度单位，所有顶点都要在相机前方。这里的 `0 0 5` 只是示例：**真实叠加需要先测量或估计物体相对相机的姿态**，标定的内参不会自动给出物体位置。程序对顶点使用标定的畸变系数；图中的边用直线连接顶点，因此强畸变时只是近似。

### 围棋盘自动姿态与投影

在原始照片上检测九个星位，估计棋盘姿态并把立方体放在中心星位附近：

```bash
python projection/project_cube.py --calibration calibration/go-camera-landscape.json \
  --image '/Users/spark/Downloads/微信图片_20261122225454_2811_124.jpg' \
  --estimate-go-pose --output projection/go-cube-2811.png
```

立方体默认边长 66 mm，`--cube-size 50` 等可调整其毫米尺寸。输入图片的方向、解码尺寸和相机设置必须与标定一致，且照片里棋盘的轴向必须符合标定文件中的 `axis_orientation`。对称棋盘的星位顺序可能随视角变化，不能据此保证物理方向的一致性。检测器输出是候选点，应检查叠加效果和星位检测结果；立方体投影只展示由当前模型估计的姿态，不证明相机的真实精度。

若先去畸变，请使用本版本 `undistort.py` 输出的新相机 JSON 和对应的去畸变图像，再检测星位；原图中的像素坐标不能直接用于校正后的图像。以前生成且不含 `grid_spacing_mm`、`axis_orientation` 的去畸变 JSON，需要重新生成。校正后的 JSON 使用新的相机矩阵和零畸变系数。

## 4. 校正镜头畸变

取得可靠的真实标定参数后，可生成校正后的图像和与它匹配的新相机参数：

```bash
python calibration/undistort.py --calibration calibration/camera.json --image photo.jpg \
  --output calibration/undistorted.png --output-calibration calibration/undistorted-camera.json
```

输入照片须与标定分辨率一致。默认 `--alpha 0` 尽可能减少黑边；`--alpha 1` 保留更多视野，可能出现黑边。输出尺寸不变，终端与输出 JSON 会记录有效区域。**对校正后的图片做投影时，使用新生成的 `undistorted-camera.json`**：它包含校正后的相机矩阵和零畸变系数，避免重复应用原镜头畸变。

## 运行测试

```bash
python -m unittest discover -s tests -v
```

测试使用临时合成图像，不会修改你的原始照片。合成测试不能替代对真实相机标定精度的验证。

## 文件结构

```text
camera-geometry/
├── README.md
├── camera-model.md
├── requirements.txt
├── calibration/
│   ├── calibrate.py
│   ├── audit_images.py
│   ├── undistort.py
│   └── chessboard.png
└── projection/
    ├── project_cube.py
    └── cube_projection.png
```

标定照片、相机参数和其他输出在运行对应步骤后产生。不要将不同分辨率或不同焦距设置拍摄的照片混用。
