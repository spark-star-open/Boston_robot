"""Command-line entry points for inspecting and running experiments."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="T-LESS PPF + ICP experiment")
    parser.add_argument("--data", type=Path, default=Path("data/tless"), help="BOP dataset root")
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect", help="inspect a BOP frame and its ground truth")
    inspect.add_argument("--scene", type=int, required=True)
    inspect.add_argument("--image", type=int, required=True)
    run = sub.add_parser("run", help="estimate one object pose")
    visualize = sub.add_parser("visualize", help="show the point clouds before and after registration")
    for command in (run, visualize):
        command.add_argument("--scene", type=int, required=True)
        command.add_argument("--image", type=int, required=True)
        command.add_argument("--object", type=int, required=True)
        command.add_argument("--model-type", choices=("cad", "reconst", "eval"), default="reconst")
        command.add_argument("--mask-index", type=int, help="optional ground-truth visible mask index (assisted experiment)")
        command.add_argument("--stride", type=int, default=4)
    run.add_argument("--output", type=Path, default=Path("results/pose.json"))
    args = parser.parse_args()
    if args.command == "inspect":
        scene_dir = args.data / "test_primesense" / f"{args.scene:06d}"
        try:
            with (scene_dir / "scene_camera.json").open() as f:
                camera = json.load(f)[str(args.image)]
            with (scene_dir / "scene_gt.json").open() as f:
                gt = json.load(f)[str(args.image)]
            depth = scene_dir / "depth" / f"{args.image:06d}.png"
            if not depth.is_file():
                raise FileNotFoundError(depth)
        except (OSError, KeyError) as exc:
            parser.exit(2, f"Cannot inspect frame: {exc}\n")
        print(json.dumps({"scene_id": args.scene, "image_id": args.image,
                          "depth_path": str(depth), "camera": camera,
                          "objects": gt}, indent=2))
        return

    import numpy as np
    from .dataset import BOPDataset
    from .geometry import depth_to_points
    from .registration import coarse_ppf, refine_icp

    try:
        dataset = BOPDataset(args.data, model_type=args.model_type)
        frame = dataset.load_frame(args.scene, args.image)
        depth = frame.depth.copy()
        if args.mask_index is not None:
            import cv2
            mask_path = (args.data / "test_primesense" / f"{args.scene:06d}" /
                         "mask_visib" / f"{args.image:06d}_{args.mask_index:06d}.png")
            mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            if mask is None or mask.shape != depth.shape:
                raise ValueError(f"Missing or invalid mask: {mask_path}")
            if frame.ground_truth[args.mask_index].obj_id != args.object:
                raise ValueError("Mask index does not correspond to the requested object")
            depth[mask == 0] = 0
        scene_points = depth_to_points(depth, frame.K, frame.depth_scale, stride=args.stride)
        model_points = dataset.load_model(args.object)
        if args.command == "visualize":
            print("Computing PPF coarse registration; this may take a while...", flush=True)
        hypotheses = coarse_ppf(model_points, scene_points)
        if not hypotheses:
            raise ValueError("PPF found no pose hypotheses")
        if args.command == "visualize":
            print(f"Refining {len(hypotheses)} PPF candidates with ICP...", flush=True)
        pairs = [(item, refine_icp(model_points, scene_points, item.pose)) for item in hypotheses]
        coarse, best = max(pairs, key=lambda pair: (pair[1].fitness, -pair[1].inlier_rmse))
        if args.command == "visualize":
            from .visualization import show_registration
            print(f"PPF votes: {coarse.votes}; ICP fitness: {best.fitness:.4f}; "
                  f"inlier RMSE: {best.inlier_rmse:.3f} mm")
            show_registration(model_points, scene_points, coarse.pose, best.pose)
            return
        result = {"scene_id": args.scene, "image_id": args.image, "object_id": args.object,
                  "model_type": args.model_type, "mask_index": args.mask_index,
                  "pose_model_to_camera_mm": np.asarray(best.pose).tolist(),
                  "icp_fitness": float(best.fitness), "icp_inlier_rmse_mm": float(best.inlier_rmse)}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(f"Saved {args.output}")
    except (OSError, KeyError, IndexError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(2, f"Experiment failed: {exc}\n")


if __name__ == "__main__":
    main()
