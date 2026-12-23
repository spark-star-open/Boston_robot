# Boston Robot | Tabletop perception and 6D pose estimation

How can a robot tell whether to trust a pose estimate? Boston Robot explores that question from the first image contour to the final decision to accept a 3D alignment.

[Tabletop segmentation](#tabletop-segmentation-and-grasp-proposals) · [Camera calibration](#camera-calibration-and-projection) · [6D registration](#6d-object-pose-estimation) · [Pose-Trust](#pose-trust) · [Setup](#requirements-and-dependencies) · [Tests](#tests)

<div align="center">
  <a href="#tabletop-segmentation-and-grasp-proposals"><img src="track1/examples/color_object_experiment/hsv/scene_01_hsv.jpg" width="32%" alt="Color contours and principal axes on a synthetic tabletop scene"></a>
  <a href="#candidate-selection"><img src="docs/images/tless-registration.gif" width="32%" alt="Rotating view of observed depth points in cyan and a registered CAD model in orange"></a>
  <a href="#camera-calibration-and-projection"><img src="docs/images/go-projection.jpg" width="32%" alt="A red wireframe cube projected onto a Go board"></a>
</div>

*Left to right — HSV segmentation on a synthetic scene, a fixed pose viewed from different angles, and a 100 mm cube projected onto a real board.*

## Pose-Trust

**When should the robot reject an estimate?** After point pair features (PPF) and iterative closest point (ICP) produce a pose, we use the final alignment score to decide whether to accept it. On 6,085 historical T-LESS requests, a fixed threshold accepted 2,362 poses. Of those, 166 failed the pose accuracy test.

| Coverage | Error rate among accepted poses | Expected error rate with random selection |
|---:|---:|---:|
| 2,362 / 6,085 = **38.82%** | 166 / 2,362 = **7.03%** | **36.63%** at the same accepted count per scene |

Coverage counts every request, including 121 with no pose. Random selection draws from available outputs within each scene. A pose passes when its symmetry-aware maximum surface distance (MSSD) is below 10% of the model diameter.

[![Pose-Trust risk versus coverage on historical T-LESS requests](research/pose_trust/figures/risk_coverage.png)](research/pose_trust/REPORT.md)

### Research results · 中文研究报告

| Study | Question | Finding |
|---|---|---|
| [I · Score and rejection](research/pose_trust/REPORT.md) | Does a high alignment score identify better poses? | The fixed threshold reduced errors among accepted poses, but it accepted fewer than four in ten requests. |
| [II · Threshold transfer](research/pose_trust_ii/REPORT.md) | Does a threshold chosen on 16 scenes work on the next one? | With a 10% risk target, pooled error was **10.22%** across 17 held-out scenes and reached **25.10%** in the worst scene. |
| [III · Predicted masks](research/pose_trust_iii/REPORT.md) | What changes when MobileSAM receives a ground-truth box and predicts the mask? | On 480 targets, correct poses fell from **230 to 216** compared with ground-truth masks. |
| [IV-A · Automatic detection](research/pose_trust_iv/REPORT.md) | Can YOLOE find the target without a ground-truth box? | At IoU ≥ 0.5, detection recall was **141/480 (29.38%)**. This missed the 50% threshold for continuing to pose estimation. |

The studies reuse T-LESS observations. The first two use known object identities and annotated masks for the main analysis. The final study measures detection only. These experiments do not establish a safety guarantee for robotic grasping.

**Code and reproduction guides** · [I](research/pose_trust/) · [II](research/pose_trust_ii/) · [III](research/pose_trust_iii/) · [IV-A](research/pose_trust_iv/)

## Selecting pose hypotheses under a fixed ICP budget

[Selection code](ppf_icp/experiments/shortlist.py) · [Visual comparison](#candidate-selection)

A point pair feature matcher can return more poses than a robot has time to refine. We compared two ways to select up to five candidates for ICP. On 304 held-out T-LESS images, scoring the initial poses against the observed depth and mask yielded **197 successful estimates**, compared with **163** when ranking by PPF votes. Median runtime rose from 0.629 to 0.703 seconds per image. Refining up to 20 candidates yielded 210 successes at 1.310 seconds per image.

Each trial used a known object ID and a ground-truth visibility mask. We counted a pose as successful when its symmetry-aware maximum surface distance (MSSD) was below 10% of the model diameter. Timings exclude training and disk I/O.

#### Data

The point-cloud animation and [side-by-side comparison](#candidate-selection) use the CAD model and masked depth samples for object 2 in scene 1, frame 1 of [T-LESS](https://cmp.felk.cvut.cz/t-less/) (Hodan et al., WACV 2017, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The animation rotates the viewpoint around a fixed pose. Cyan marks measured points and orange marks the model surface.

## Requirements and Dependencies

The tabletop and projection demos use the included images, NumPy, and OpenCV. Run the following in a macOS or Linux shell with Python 3.13.

```bash
git clone https://github.com/spark-star-open/Boston_robot.git
cd Boston_robot
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For YOLO segmentation, also install [requirements-yolo.txt](requirements-yolo.txt). The [3D demo](#6d-object-pose-estimation) uses a separate Python 3.10–3.12 environment with Open3D and OpenCV contrib.

## Tabletop Segmentation and Grasp Proposals

The pipeline segments a photograph by intensity, HSV color range, or YOLO instance masks. Principal component analysis estimates the center and major axis of each mask. The grasp check looks for opposing contacts and tests the fingers for collisions with nearby masks and the image boundary.

<div align="center">
  <img src="track1/images/tabletop/light.jpg" width="32%" alt="Original tabletop photograph">
  <img src="docs/images/tabletop-mask.png" width="32%" alt="Binary foreground mask">
  <img src="docs/images/tabletop-pose.jpg" width="32%" alt="Estimated object axes and proposed parallel-jaw grasps">
</div>

### Quick Start

From the repository root, segment the green and black objects in the photograph above.

```bash
python -m track1 track1/images/tabletop/light.jpg --mode hsv --min-area 900 --kernel-size 5 \
  --hsv-band 35 65 40 85 255 255 --hsv-band 0 0 0 179 255 118 \
  --output results/demo/pose.jpg --mask-output results/demo/mask.png \
  --json-output results/demo/poses.json
```

Expect two objects. In `pose.jpg`, blue lines mark the major axes and red lines show proposed grasps. In `poses.json`, `pose.center` is in pixels from the top left and `pose.angle_deg` is clockwise from the positive x-axis, modulo 180°. Physical grasping requires depth, calibration, and 3D collision checks.

### Segmentation Benchmarks

On seven synthetic test images with 17 objects, enabling `--split-touching` increased grayscale matches from 14 to 16 at the same 100-pixel minimum area. The occluded pair still merged into a single mask.

[Segmentation code](track1/segmentation.py) · [Grasp checks](track1/grasp_check.py) · [Benchmark settings](track1/benchmarks/profiles.json)

## Camera Calibration and Projection

Nine star points on a Go board provide known planar correspondences. The demo estimates the board pose from the undistorted photograph and projects the eight corners of a cube using the matching camera matrix.

![A cube in world coordinates and its perspective projection using the default camera model](camera-geometry/projection/cube_projection.png)

### Quick Start

The diagram above uses the default camera model. To project the cube onto the real board in the opening gallery, run the following from the repository root.

```bash
python camera-geometry/projection/project_cube.py --estimate-go-pose \
  --calibration camera-geometry/calibration/go-pose-undistorted-camera.json \
  --image camera-geometry/calibration/go-pose-undistorted-2812.jpg \
  --cube-size 100 --output results/demo/go-cube.jpg
```

### Evaluation

Across 19 landscape photographs, each trial estimated the board pose from eight star points and predicted the ninth. The root mean square error was **1.432 pixels over 171 predictions**. None of the points fell in the outermost 10% of the image, so edge distortion remains untested in this split.

[Calibration code](camera-geometry/calibration/calibrate_go_board.py) · [Projection code](camera-geometry/projection/project_cube.py) · [Per-point errors](camera-geometry/calibration/go-validation-landscape.json)

## 6D Object Pose Estimation

The single-frame demo back-projects masked depth pixels into a point cloud, generates poses with PPF, and refines them with point-to-plane ICP. The output is a 4 × 4 model-to-camera transformation with translation in millimeters.

### Candidate Selection

![Side views of two ICP results on the same frame. Candidate 2 has a 77.42 mm error and candidate 3 has a 3.53 mm error.](docs/images/icp-candidates.png)

In this frame, the candidate with the highest ICP fitness puts much of the model in front of the measured surface. A joint score combining geometry, silhouette overlap, depth agreement, and coverage selects candidate 3, shown in the animation above. This example compares poses **after** refinement. The 304-image study selects which poses to send to ICP **before** refinement.

### Quick Start

1. Download the base archive, object models, and PrimeSense test subset for T-LESS from [BOP](https://bop.felk.cvut.cz/datasets/#T-LESS). Extract the base archive into `ppf_icp/data/` and the other two archives into `ppf_icp/data/tless/`. Check that `models_cad/` and `test_primesense/` are directly under `tless/`.
2. In a new shell, start at the repository root and run the baseline for object 2 in scene 1. Building the PPF model can take several minutes on a CPU.

```bash
cd ppf_icp
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m ppf_icp --data data/tless run \
  --scene 1 --image 1 --object 2 --model-type cad --mask-index 0 \
  --output results/demo/pose.json
```

The mask index selects the first annotated instance. This baseline uses ICP fitness and a different CAD sampling density from the archived example, so its result can differ from the animation. The [research scripts](ppf_icp/experiments/) require additional measurement archives that are not included in the repository.

## Tests

From the repository root, use the NumPy and OpenCV environment for the first two suites.

```bash
python -m unittest discover -s track1/tests
(cd camera-geometry && python -m unittest discover -s tests)
```

For the registration suite, run `python -m pytest tests` inside `ppf_icp/` using its own environment.

## Additional Documentation

The three implementations live in [track1/](track1/), [camera-geometry/](camera-geometry/), and [ppf_icp/](ppf_icp/). [Project reports](docs/reports/) and [earlier implementations](legacy/README.md) are kept separately.

The original experiment notes are in Chinese.

* [Tabletop segmentation](track1/README.md) · [Benchmark results](track1/benchmarks/README.md) · [HSV and YOLO comparison](track1/examples/color_object_experiment/README.md) · [YOLO annotations](track1/examples/yolo_manual_demo/README.txt)
* [Camera model](camera-geometry/camera-model.md) · [Calibration guide](camera-geometry/README.md)
* [PPF and ICP](ppf_icp/README.md) · [Candidate selection results](ppf_icp/experiments/RESULTS.md) · [Study protocol](ppf_icp/experiments/README.md) · [Iteration budgets](ppf_icp/experiments/RESEARCH2.md) · [S7 experiments](ppf_icp/study3/README.md)
