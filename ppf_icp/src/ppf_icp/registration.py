"""PPF coarse matching and point-to-plane ICP refinement.

All coordinates and distances are in millimetres. Poses map model to camera.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CoarseResult:
    pose: np.ndarray
    votes: int


@dataclass(frozen=True)
class ICPResult:
    pose: np.ndarray
    fitness: float
    inlier_rmse: float


def _points(value, name):
    points = np.asarray(value, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
        raise ValueError(f"{name} must be an Nx3 array with at least 3 points")
    if not np.isfinite(points).all():
        raise ValueError(f"{name} must contain only finite points")
    return points


def _open3d():
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError("Open3D is required for normal estimation and ICP; install project dependencies") from exc
    return o3d


def _cloud(points, radius, neighbors, *, scene):
    if radius <= 0 or neighbors < 3:
        raise ValueError("normal_radius must be positive and normal_neighbors must be at least 3")
    o3d = _open3d()
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=neighbors))
    if scene:
        # BOP depth points are in camera coordinates; orient visible normals to camera.
        cloud.orient_normals_towards_camera_location(np.zeros(3))
    else:
        # Models are centered near the origin, with normals oriented away from their centroid.
        normals = np.asarray(cloud.normals).copy()
        outward = points - points.mean(axis=0)
        normals[np.sum(normals * outward, axis=1) < 0] *= -1
        cloud.normals = o3d.utility.Vector3dVector(normals)
    return cloud


def coarse_ppf(model_points, scene_points, *, model_sample_step=0.05,
               distance_step=0.05, num_angles=30, scene_sample_step=0.05,
               scene_distance=0.03, max_hypotheses=5, normal_radius=5.0,
               normal_neighbors=30):
    """Return highest-vote PPF model-to-camera hypotheses, using OpenCV contrib."""
    model = _points(model_points, "model_points")
    scene = _points(scene_points, "scene_points")
    if not (0 < model_sample_step <= 1 and 0 < distance_step <= 1 and
            0 < scene_sample_step <= 1 and 0 < scene_distance <= 1):
        raise ValueError("PPF sampling and distance parameters must be in (0, 1]")
    if num_angles < 1 or max_hypotheses < 1:
        raise ValueError("num_angles and max_hypotheses must be positive")
    try:
        import cv2
        detector_type = cv2.ppf_match_3d.PPF3DDetector
    except (ImportError, AttributeError) as exc:
        raise RuntimeError("OpenCV contrib with ppf_match_3d Python bindings is required") from exc
    model_cloud = _cloud(model, normal_radius, normal_neighbors, scene=False)
    scene_cloud = _cloud(scene, normal_radius, normal_neighbors, scene=True)
    model_with_normals = np.ascontiguousarray(np.hstack((model, np.asarray(model_cloud.normals))), dtype=np.float32)
    scene_with_normals = np.ascontiguousarray(np.hstack((scene, np.asarray(scene_cloud.normals))), dtype=np.float32)
    detector = detector_type(float(model_sample_step), float(distance_step), int(num_angles))
    detector.trainModel(model_with_normals)
    poses = detector.match(scene_with_normals, float(scene_sample_step), float(scene_distance))
    results = [CoarseResult(np.asarray(item.pose, dtype=np.float64).reshape(4, 4).copy(), int(item.numVotes)) for item in poses]
    results.sort(key=lambda result: result.votes, reverse=True)
    return results[:max_hypotheses]


def refine_icp(model_points, scene_points, initial_pose, *, max_correspondence_distance=5.0,
               max_iterations=50, normal_radius=5.0, normal_neighbors=30):
    """Refine a model-to-camera pose with Open3D point-to-plane ICP."""
    model = _points(model_points, "model_points")
    scene = _points(scene_points, "scene_points")
    pose = np.asarray(initial_pose, dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("initial_pose must be a finite 4x4 matrix")
    if max_correspondence_distance <= 0 or max_iterations < 1:
        raise ValueError("max_correspondence_distance and max_iterations must be positive")
    o3d = _open3d()
    source = o3d.geometry.PointCloud()
    source.points = o3d.utility.Vector3dVector(model)
    target = _cloud(scene, normal_radius, normal_neighbors, scene=True)
    result = o3d.pipelines.registration.registration_icp(
        source, target, float(max_correspondence_distance), pose,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=int(max_iterations)),
    )
    return ICPResult(np.asarray(result.transformation).copy(), float(result.fitness), float(result.inlier_rmse))
