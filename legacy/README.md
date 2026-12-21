# Earlier tabletop experiments

For the current implementation, start with [Track 1](../track1/README.md). This folder preserves earlier versions, their inputs, and their recorded outputs.

* [scripts/](scripts/) and [src/](src/) contain the original segmentation, pose, and evaluation code. The scripts resolve [data/](data/) and [outputs/](outputs/) relative to this folder.
* [examples/](examples/) and [object_Pose_estimation/](object_Pose_estimation/) contain introductory demos.
* [archive/](archive/) keeps the early scripts alongside their original `track1_assets/` and `.weights/` directories. Some historical scripts still refer to files on the original Windows machine.
* [bundles/](bundles/) contains the two original ZIP distributions. Their unpacked examples now live in [track1/examples/](../track1/examples/).
* [Project reports](../docs/reports/) include the original slides and handouts.

## Run the earlier pipeline

From the repository root, activate the environment described in the [main README](../README.md). The first command writes to a separate output directory. The second evaluates the stored reference predictions.

```bash
python legacy/scripts/run_pipeline.py legacy/data/raw/s01_portrait_1024x1460_cec769fe10.jpg \
  --output-dir results/legacy-demo
python legacy/scripts/evaluate.py
```
