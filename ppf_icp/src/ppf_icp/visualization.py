"""Interactive views of a model and a scene in their actual coordinates."""

import numpy as np


def show_registration(model_points, scene_points, coarse_pose, refined_pose):
    """Display the unaligned model, the PPF pose, and its ICP refinement."""
    import open3d as o3d

    scene = o3d.geometry.PointCloud()
    scene.points = o3d.utility.Vector3dVector(np.asarray(scene_points))
    scene.paint_uniform_color([0.1, 0.55, 0.95])

    print("Blue = scene; orange = object model. Close each window to continue.", flush=True)
    stages = [
        ("1/3 Before registration", np.eye(4)),
        ("2/3 After PPF", coarse_pose),
        ("3/3 After ICP", refined_pose),
    ]
    for title, pose in stages:
        model = o3d.geometry.PointCloud()
        model.points = o3d.utility.Vector3dVector(np.asarray(model_points).copy())
        model.paint_uniform_color([1.0, 0.55, 0.1])
        model.transform(np.asarray(pose))
        print(f"Showing {title}", flush=True)
        o3d.visualization.draw_geometries(  # pyright: ignore[reportAttributeAccessIssue]
            [scene, model], window_name=title, width=1000, height=750
        )
