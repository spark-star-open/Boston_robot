# Object Pose Estimation (Track 1)

> Date: 2026-11-12

Simple 2D object pose estimator:
**threshold → `cv2.findContours` → PCA → parallel-jaw gripper on the short axis.**

## Install

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -r requirements.txt
pip install ultralytics                              # optional, for YOLO mode
```

## Usage

```bash
python make_sample.py                                # synthetic image with known angles
python main.py --image data/sample.png               # grayscale + Otsu (auto-invert)
python main.py --image data/my_table.jpg --invert    # dark objects on a bright table
python main.py --image data/my_table.jpg --mode color --lower 35 60 60 --upper 85 255 255
python main.py --image data/my_table.jpg --mode bg   # uniform table, any object colour (dark / bright / coloured)
python main.py --image data/my_table.jpg --mode bg --hull --drop-border   # fill notches, drop edge artefacts
python main.py --image data/my_table.jpg --mode yolo --conf 0.1   # next step: YOLO segmentation + same PCA; box + class + confidence, lower --conf finds more
pytest -q                                            # unit tests
```

Outputs go to `results/`: `*_pose.png` (overlay), `*_mask.png` (all modes, including YOLO), `*_poses.json`.

Overlay legend: **magenta arrow = long axis**, **red arrow = short axis**, **yellow = parallel-jaw gripper** (two fingers + bar, closes along the short axis), green = object mask, blue box = YOLO detection (`class confidence`).

## Algorithm

| Step | Function | Notes |
|---|---|---|
| 1. Segment | `segment_gray` / `segment_color` / `segment_background` / `clean_mask` | Otsu on gray; HSV `inRange`; or `bg`: Lab distance to a fitted table-colour surface (finds dark, bright and coloured objects, ignores vignetting); morphology open/close |
| 2. Separate objects | `split_objects` | `cv2.findContours` (external), filled per-contour mask, `min_area` filter |
| 3. PCA | `pca_pose` | covariance of object pixels (x, y) → eigenvectors; 1st = long axis, 2nd = short axis |
| 4. Gripper | `gripper_geometry`, `draw_pose` | jaws at ±(short_len/2 + margin) along the short axis, fingers parallel to long axis |

**Input:** BGR image. **Output per object:** centre (x, y), long/short axis unit vectors, extents along each axis (px), angle of long axis (deg, image coords, y down), area.

> **Axis order:** NumPy is (row, col) = (y, x); OpenCV is (x, y). The only place that swaps is `mask_to_xy()`; everything else stays (x, y). If your gripper draws in the wrong place, check there first.

**About YOLO output:** each detection is drawn with a box labelled `class confidence`. Confidence is per detection (0-1); mAP is a dataset-level metric computed against labelled ground truth, so it cannot be shown on a single image. A COCO-pretrained model only knows 80 classes, so other objects (e.g. toys) are not detected.

## Results on my own photo

Test image `data/my_table.jpg` (4096 × 3072): a black Logitech mouse and two small coloured toys (green, yellow) on a light-grey desk. The same image goes through the same PCA + gripper step; **only the segmentation changes**. Figures below are downscaled copies (`docs/figures/`); full-resolution overlays, masks and JSON are in `results/`.

![input photo](docs/figures/my_table_input.jpg)

### 1. Grayscale threshold (`--mode gray`)

![gray result](docs/figures/my_table_gray_pose.jpg)

- **Finds objects of very different colours.** The black mouse and both toys are picked up because the method only needs a brightness difference from the table, so there is no colour range to tune.
- **Also picks up shadows and dark regions.** The largest false detection (#0, ~1.09 M px, long axis 2583 px) is the dark shaded strip along the left edge of the photo, which is simply darker than the rest of the desk.
- **Over-segmentation.** 11 detections for 3 real objects: 1 shaded region + 7 small fragments (584 – 2566 px) around the toys and at the image edge. The toys are also only partly covered: their bright parts are close to the table's brightness and fall on the background side of the threshold.
- The mouse (#2) is segmented well: angle −65.4°, long axis 1804 px.

### 2. Colour threshold (`--mode color`)

![color result](docs/figures/my_table_color_pose.jpg)

- **Only finds colours inside the HSV range.** Both toys are found, but the **black mouse is missed completely**: black, white and grey objects have almost no saturation, so no hue range can describe them. Covering several colours needs several ranges, and a range tuned for green would miss the yellow toy.
- **Over-segmentation.** 8 detections for 2 real objects: the green toy is split into 3 pieces (#0, #1, #3) and the yellow toy into 5 (#2 plus four small blobs). Differently coloured parts (the toy's white face, the green clothes on the yellow toy, the dark brown shoes) fall outside the range and cut the object apart.
- **Fragments give meaningless poses.** The three pieces of the green toy report 51°, 31° and 65°, although it is a single object.

### 3. YOLO segmentation (`--mode yolo`, `yolov8n-seg.pt`)

![yolo result](docs/figures/my_table_yolo_pose.jpg)

- **One clean instance per recognised object.** The mouse is detected as `mouse` with confidence 0.948, one mask and one box: angle −67.2°, long axis 1813 px, short axis 1104 px. No shadow, no fragments.
- **Only detects what it was trained on.** The model is pretrained on COCO (80 classes) and "mouse" is one of them; the two toys belong to no class, so they are not detected at all.
- The mask comes from a polygon at model resolution, so its boundary is a little rougher than a threshold mask.

### Comparison

| | Gray | Color | YOLO |
|---|---|---|---|
| Detections | 11 | 8 | 1 |
| Real objects found (of 3) | 3, toys only partly | 2 (toys), mouse missed | 1 (mouse), toys missed |
| False / fragment detections | 8 (1 shaded region + 7 fragments) | 6 fragments | 0 |
| Sees black / white / grey objects | yes | no | if the class is known |
| Fooled by shadows / dark edges | yes | mostly no | no |
| Splits one object into several | yes | yes | no |
| Needs tuning | threshold, invert | HSV range per colour | model, `--conf`, class list |
| Mouse angle / long axis | −65.4° / 1804 px | – | −67.2° / 1813 px |

### Findings

1. **Thresholding asks "does this pixel look like the table?", not "what is an object?"** Shadows count as objects, and an object whose surface varies (face, highlight, clothes) breaks into pieces. `findContours` turns every connected piece into its own object, and PCA on a fragment returns an axis that has nothing to do with the real object.
2. **Gray and colour fail in opposite ways.** Gray sees every kind of colour but also the shadows; colour ignores the shadows but is blind to black / white / grey and to anything outside its range.
3. **YOLO is robust but closed-set.** Where it recognises an object it gives a clean, whole mask and a confidence score; for anything outside its training classes it silently returns nothing.
4. **PCA itself is not the weak point.** When the mask is good, the very different methods agree: gray and YOLO differ by only 1.8° on the mouse.

Possible next steps: merge fragments (morphological closing, minimum-area filter), model the table background (`--mode bg`), fine-tune YOLO on the toys or use open-vocabulary / promptable segmentation (e.g. YOLO-World, SAM).

## Layout

```
main.py                  CLI
make_sample.py           synthetic test image + ground truth
src/pose_estimation/     core.py (classical pipeline), yolo_seg.py (YOLO variant)
docs/figures/            downscaled result figures used in this README
tests/test_pose.py       pytest
NOTEBOOK.md              experiment log (what I tried, screenshots, errors)
CHANGELOG.md
```

## Known limitations

- 2D only (image-plane angle); no depth, no 3-D orientation.
- `gray` only sees brightness, `color` only sees hue (black/gray objects are invisible to it); `bg` assumes a roughly uniform table, shadows may still be included.
- Thresholding needs contrast between object and table; shadows and touching objects merge into one contour (motivation for YOLO segmentation).
- PCA axes are ambiguous for nearly square / round objects (eigenvalues almost equal).

---

# 3D Object Pose Estimation on T-LESS (PPF + Imp2D3D)

> Date: 2026-12-11

Building on our team's initial 3-view T-LESS registration experiment, we ran a controlled **100-instance diagnosis** across 12 PrimeSense scenes (**65 high-visibility `>= 0.85` + 35 occluded `0.35–0.85`**) to pinpoint why standard Point-to-Point ICP often fails to improve PPF poses—and integrated a targeted **4-stage `Imp2D3D` pipeline** to fix it.

## Why Baseline ICP Fails (100-Instance Diagnosis)

- **66 / 100 instances stuck or degraded** vs. PPF Top-1 (`28` degraded, `38` unchanged, only `34` improved).
- **Mean translation error worsened** from `14.50 mm` (PPF Top-1) to `16.27 mm` (BaseICP).
- **Occluded recall dropped** from `68.6%` to `60.0%` (`n = 35`).
- **Root causes identified**:
  1. **Backside attraction**: full CAD model vertices (invisible from a single depth camera) pull the pose off-center.
  2. **Edge flying pixels & occlusion clutter**: uncleaned `mask_visib` boundaries contaminate L2 nearest-neighbor fitting.
  3. **Flat-surface sliding & local minima**: fixed single-scale Point-to-Point ICP cannot recover from coarse PPF traps or outliers.
  4. **3D-only scoring blindness**: local 3D point fitness can still favor shifted poses on symmetric objects.

## Proposed Pipeline: `Imp2D3D`

All building blocks are adapted from classic registration and hypothesis-verification literature, integrated to address the failure modes above:

1. **Scene Cloud Cleaning** (`src/pose_3d/tless_io.py`): 2 px mask erosion + k-NN Statistical Outlier Removal (SOR, `k=10, 1.5σ`) to suppress PrimeSense edge flying pixels.
2. **Dynamic Visible-Surface Culling** (`src/pose_3d/icp.py`): keeps only front-facing model normals (`dot(n_cam, -ray) > 0.05`) at each iteration to stop backside pull.
3. **Coarse-to-Fine Hybrid Point-to-Plane + Tukey IRLS** (`src/pose_3d/icp.py`): 3-stage threshold schedule (`0.18d → 0.08d → 0.035d`), normal compatibility filter (`cos > 0.35`), Tukey biweight kernel, and a `0.08` Point-to-Point anchor to prevent planar/cylindrical sliding.
4. **Top-8 Multi-Hypothesis 2D/3D Verification** (`src/pose_3d/ppf.py`, `src/pose_3d/icp.py`): refines Top-8 clustered PPF hypotheses and re-scores using 2D mask silhouette IoU, visible coverage, and an occlusion-aware Z-buffer depth rule (`dz < -tol` penalized as penetration/floating; `dz > +tol` outside mask allowed as occlusion).

## Results on T-LESS (100 Stratified Instances, Scenes 1–12)

![Ablation chart](results/ppt_assets/chart_ablation.png)

| Method | Mean ADD(-S) | Median ADD(-S) | Mean Trans | Recall @ 0.1d | Recall @ 0.2d |
|---|---:|---:|---:|---:|---:|
| `ppf_top1` | 9.56 mm | 7.69 mm | 14.50 mm | 78.0% | 97.0% |
| `ppf_base_icp` (Point-to-Point) | 9.24 mm | 6.97 mm | 16.27 mm (worse) | 80.0% | 97.0% |
| `ppf_imp_icp_top1` | 8.30 mm | 6.05 mm | 12.95 mm | 82.0% | 97.0% |
| `ppf_imp_icp_topk` (3D-only, Top-8) | 6.25 mm | 5.35 mm | 10.40 mm | 90.0% | 100.0% |
| **`ppf_imp_icp_2d3d` (Proposed)** | **6.08 mm** | **4.94 mm** | **9.94 mm (-38.9%)** | **94.0%** | **100.0%** |

**Stratified Recall @ 0.1d by Visibility**

![Stratified recall chart](results/ppt_assets/chart_2d3d_stratified.png)

- High visibility (`visib_fract >= 0.85`, `n = 65`): PPF `83.1%` → BaseICP `90.8%` → **`Imp2D3D 95.4%`**
- Occluded (`visib_fract < 0.85`, `n = 35`): PPF `68.6%` → BaseICP `60.0%` → Imp3D `85.7%` → **`Imp2D3D 91.4%`**

## Visual Overlays

Green = GT, Orange = PPF Top-1, Blue = BaseICP, Magenta = Imp2D3D.

- `s01 f001 obj02` (teammate Slide 12 case — `6.32 → 2.52 mm`): `results/vis_tless_cases/case_s01_f001_obj02.png`
- `s05 f007 obj27` (occluded `vis=0.67` — `28.21 → 3.90 mm`): `results/vis_tless_cases/case_s05_f007_obj27.png`
- `s01 f001 obj25` (ADD-S blind spot — `8.82 mm` passes `0.1d`, still visually tilted ~35°): `results/vis_tless_cases/case_s01_f001_obj25.png`
- `s08 f001 obj22` (failure case — missing shiny metal pins cause 180° flip, `47.41 mm`): `results/vis_tless_cases/case_s08_f001_obj22.png`

## Limitations & Next Steps

- **Missing depth on shiny metal pins** (`obj22`): pure depth geometry cannot distinguish 180° flips when pins vanish in PrimeSense depth; fuse RGB edge / Colored ICP cues.
- **ADD-S metric blind spot** (`obj25`): nearest-neighbor distance can pass `0.1d` despite ~35° rotation error; report MSSD and 2D IoU alongside ADD-S.
- **Ground-truth masks & speed**: evaluation currently uses T-LESS `mask_visib` in pure Python (~19–26 s/instance). Next step: integrate predicted YOLO/SAM masks and optimize with C++/Open3D.

## 3D Module Layout & Reproduce

```text
src/pose_3d/
  tless_io.py      # ASCII PLY loader, depth back-projection, erosion, SOR
  ppf.py           # Vectorized Drost PPF matcher with Top-K pose clustering
  icp.py           # Baseline Pt2Pt ICP, hybrid Pt2Plane+Tukey ICP, Z-buffer scoring
  metrics.py       # ADD / ADD-S (symmetry-aware) & R/t error
scripts/
  eval_tless_ppf_icp.py      # 100-instance stratified benchmark
  visualize_tless_cases.py   # RGB overlay generator
  make_ppt_assets.py         # Matplotlib charts & 3D hero figure
  build_ppt.py               # 15-slide presentation builder
results/
  tless_ppf_icp_eval.json    # Full per-instance metrics
  ppt_assets/                # Figures used in README and slides
  vis_tless_cases/           # 4-panel RGB overlay comparisons
PPF_ICP_Improvement_Report.pptx  # Final 15-slide presentation
```

Run the benchmark (requires T-LESS `models_cad/` and `test_primesense/` under `tless/`):

```bash
python scripts/eval_tless_ppf_icp.py --scenes 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 --frames-per-scene 3 --max-instances 100 --max-high-vis 65 --max-occluded 35 --out results/tless_ppf_icp_eval.json
python scripts/visualize_tless_cases.py
```

## References

- Drost, B., et al. (2010). *Model Globally, Match Locally: Efficient and Robust 3D Object Recognition*. CVPR.
- Chen, Y., & Medioni, G. (1992). *Object Modelling by Registration of Multiple Range Images*. Image and Vision Computing.
- Rusinkiewicz, S., & Levoy, M. (2001). *Efficient Variants of the ICP Algorithm*. 3DIM.
- Aldoma, A., et al. (2012). *A Global Hypotheses Verification Method for 3D Object Recognition*. ECCV.
- Vidal, J., et al. (2018). *A Method for 6D Pose Estimation of Free-Form Rigid Objects Using Point Pair Features*. Sensors.
