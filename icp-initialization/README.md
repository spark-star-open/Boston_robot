# How far can ICP recover from a pose error?

A controlled experiment on T-LESS depth observations. Each trial starts from a known pose offset. Three input filters share the same initial transform, sampled depth points and rigid point-to-point ICP solver. The experiment measures local recovery given a known object, a visible mask and an initial pose.

![ICP recovery by starting offset](results/original.png)

## Key observations

The table uses the annotated mask. A run passes when its final rotation error is at most 5 degrees **and** its translation error is at most 5 mm. Each row uses the same 36 views and three directions per view.

| Starting offset | Raw ICP | Median depth filter | CAD distance filter |
|---|---:|---:|---:|
| 5° and 10 mm | 15/108 | 28/108 | **44/108** |
| 5° and 20 mm | 10/108 | **16/108** | 6/108 |

At 10 mm, the CAD filter recovered 35 failures and lost 6 passes relative to raw ICP. At 20 mm, it recovered 3 and lost 7. A filter based on the initial pose can remove valid points when that pose is far off. This is a possible explanation to investigate. The two rows illustrate a change in ranking, not a universal cutoff.

The ranking of the leading method in both rows also holds when maximum surface error must be below 10% of the model diameter. The corresponding counts are 35, 62, 80 at 10 mm and 26, 43, 24 at 20 mm. These are single-threshold diagnostics.

[All conditions](results/summary.csv) · [Per-trial data](results/scored.csv) · [Mask expansion](results/expanded.png) · [3D example](results/example.png)

## Reproduce on a CPU

Use Python 3.12 in this directory. The compact input sample is included. Open `results/index.html` locally for the interactive viewer in Chinese. GitHub's file view shows HTML source.

```sh
python -m pip install -r requirements.txt
python study.py --jobs 2
python score.py
python report.py
```

Generated files go to `rerun/`. For a one-view check, replace the study command with `python study.py --quick --jobs 1`. Use the same sample directory for all steps. The PNGs are static illustrations of the full experiment.

## Protocol

- [Manifest](sample/manifest.csv) lists the object, scene, frame and zero-based instance index. Objects 18, 21 and 22 have no annotated symmetry in the model metadata. Each has three scenes with two observations per visibility band per scene. The bands are [0.4, 0.8) and [0.8, 1]. Within each band the two indices are floor(n/4) and floor(3n/4) after sorting by frame. There are 36 distinct frames from seven scenes.
- Back-project positive depth through the camera intrinsics. Compare the original visible mask with a 7 × 7 square dilation. Both clouds use shared random pixel priorities and up to 512 points. Expansion simulates boundary leakage. It does not measure the performance of a segmentation network.
- Apply rotations of 0, 5, 15, 30 or 50 degrees about the model origin and translations of 0, 5, 10, 20 or 30 mm in the camera frame. Three seeded direction pairs per observation, shared across offsets. The zero-offset control runs once. 36 × (24 × 3 + 1) = 2,628 starting poses. Two masks and three methods give 15,768 trials. Repeats on a frame are dependent.
- **Raw** keeps all sampled observations. **Median** keeps points within one object diameter of the median depth. **Surface** keeps points within 0.15 diameters of their nearest initially transformed CAD sample. Filters run once before ICP. Fewer than 30 retained points counts as failure. The median comparator was added after the initial two-method experiment. This analysis is exploratory.
- [Trimesh 5.2.5 ICP](https://github.com/mikedh/trimesh/blob/5.2.5/trimesh/registration.py) aligns observations to 4,096 CAD surface samples. Scale and reflection are disabled. Stop after 35 iterations or a cost improvement below 1e-5. The transform is inverted for model-to-camera evaluation. No candidate generator or detector is evaluated.
- [Surface scoring](https://bop.felk.cvut.cz/tasks/) uses every vertex of the corresponding BOP evaluation model. With identity as the only annotated symmetry, ADD and MSSD reduce to the mean and maximum corresponding vertex displacement. The two surface checks use strict error < 0.1 diameter. This is not the multi-metric BOP leaderboard score.

## Files and data provenance

- `study.py` writes `trials.csv` and `poses.npz`. Row i matches array i in `camera_from_model`, containing initial and final 3 × 4 transforms in millimetres. A rejected fit has a NaN final transform.
- `score.py` checks pairing and transforms, then writes `scored.csv` and `summary.csv`. The pass columns in the summary are counts. Divide by n for rates. `report.py` uses `viewer.html.in` to generate the HTML explorer and `grid.csv`.
- `sample/` contains derived point sets, intrinsics, annotations, sampled CAD points and evaluation vertices. To rebuild them from [BOP T-LESS](https://bop.felk.cvut.cz/datasets/), use `python prepare.py PATH_TO_TLESS` with `models_cad` and `test_primesense`, run the study, then `python score.py --dataset PATH_TO_TLESS` with `models_eval`.
- Data attribution: T. Hodaň, P. Haluza, Š. Obdržálek, J. Matas, M. Lourakis and X. Zabulis. [T-LESS: An RGB-D Dataset for 6D Pose Estimation of Texture-less Objects](https://cmp.felk.cvut.cz/t-less/), WACV 2017. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include selection, dilation, back-projection, surface sampling, simulated pose errors and plots.
- Background: [Besl and McKay (1992)](https://graphics.stanford.edu/~smr/ICP/comparison/besl-mckay-icp-pami92.pdf) and [Rusinkiewicz and Levoy (2001)](https://graphics.stanford.edu/papers/fasticp/). This project uses the public Trimesh solver as a dependency. Its contribution is the paired experiment and analysis.
