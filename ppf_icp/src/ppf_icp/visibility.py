"""Dynamic partial-view ICP. All distances are in millimetres."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def _zbuffer(points, K, shape):
    """Indices of front-layer samples in an already front-facing camera cloud.

    A one-pixel splat radius reduces holes from sparse CAD samples. Allow a
    1.5 mm depth difference across neighbours on sloped surfaces. This is a
    point approximation to self-occlusion, not a triangle rasterizer.
    """
    height, width = shape
    projected = points @ K.T
    uv = np.rint(projected[:, :2] / projected[:, 2:3])
    inside = np.flatnonzero(
        (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    )
    if not len(inside):
        return inside
    x, y = uv[inside].astype(np.intp).T
    depth = points[inside, 2]
    # Crop to projected bounds plus a one-pixel guard on all sides.
    x -= x.min() - 1
    y -= y.min() - 1
    stride = x.max() + 2
    pixels = y * stride + x
    buffer = np.full((y.max() + 2) * stride, np.inf)
    np.minimum.at(buffer, pixels, depth)
    nearest = buffer[pixels]
    for step in (
        -stride - 1,
        -stride,
        -stride + 1,
        -1,
        1,
        stride - 1,
        stride,
        stride + 1,
    ):
        np.minimum(nearest, buffer[pixels + step], out=nearest)
    return inside[depth <= nearest + 1.5]


def _step(source, target, normals, tukey, anchor, cutoff):
    """Solve one linearized point-to-plane step about the inlier centroid."""
    delta = target - source
    residual = np.einsum("ij,ij->i", delta, normals)
    if tukey:
        # Median absolute residual about zero also accommodates a large
        # coherent initial offset. Bound the scale in sparse/noisy frames.
        scale = np.clip(
            4.685 * 1.4826 * np.median(np.abs(residual)), 0.35 * cutoff, cutoff
        )
        weights = np.maximum(0.0, 1.0 - (residual / scale) ** 2) ** 2
        if np.count_nonzero(weights) < 6:
            return None
    else:
        weights = np.ones(len(source))
    center = weights @ source / weights.sum()
    centered = source - center
    jacobian = np.column_stack((np.cross(centered, normals), normals))
    weighted = jacobian.T * weights
    gram = weighted @ jacobian
    rhs = weighted @ residual
    if anchor:
        # Add 0.05 * weighted point-to-point loss to constrain sliding.
        # The rotation/translation cross term vanishes at the weighted centroid.
        covariance = centered.T @ (centered * weights[:, None])
        gram[:3, :3] += 0.05 * (np.trace(covariance) * np.eye(3) - covariance)
        gram[3:, 3:] += 0.05 * weights.sum() * np.eye(3)
        rhs[:3] += 0.05 * (weights @ np.cross(centered, delta))
        rhs[3:] += 0.05 * (weights @ delta)
    # Minimum-norm solution also works for planar, rank-deficient matches.
    step = np.linalg.lstsq(gram, rhs, rcond=1e-10)[0]
    angle, shift = np.linalg.norm(step[:3]), np.linalg.norm(step[3:])
    if angle < 1e-5 and shift < 1e-3:
        return None
    step /= max(1.0, angle / 0.15, shift / (0.5 * cutoff))
    return center, Rotation.from_rotvec(step[:3]).as_matrix(), step[3:]


def refine_visible(
    model,
    normals,
    scene,
    scene_normals,
    initial_pose,
    K,
    shape,
    mode,
    *,
    iterations=20,
    cutoff=5.0,
):
    """Return a refined model-to-camera matrix without modifying the inputs.

    Inputs are Nx3 positions in mm with corresponding normals (outward on the
    model), a 4x4 pose, a pinhole camera matrix, and (height, width). Each
    iteration pairs retained model points with their nearest scene points
    within cutoff. Modes:

    * full: point-to-plane ICP on all supplied model samples.
    * normal: recompute front-facing samples from the camera origin.
    * zbuf: also remove off-screen and self-occluded points via _zbuffer.
    * tukey: apply Tukey IRLS after z-buffer filtering.
    * anchor: add a 0.05 point-to-point constraint after z-buffer filtering.
    * robust: use both the Tukey weights and the anchor after filtering.

    Updates are capped at 0.15 rad and cutoff/2 mm at the inlier centroid.
    Insufficient correspondences stop refinement at the last valid pose.
    No ground-truth pose, mask, or other privileged information is accessed.
    """
    if mode not in ("full", "normal", "zbuf", "tukey", "anchor", "robust"):
        raise ValueError("mode must be full, normal, zbuf, tukey, anchor, or robust")
    if (
        not isinstance(iterations, (int, np.integer))
        or iterations < 1
        or not np.isfinite(cutoff)
        or cutoff <= 0
    ):
        raise ValueError("iterations and cutoff must be positive")
    model, normals, scene, scene_normals, initial_pose, K = (
        np.asarray(x, dtype=np.float64)
        for x in (model, normals, scene, scene_normals, initial_pose, K)
    )
    for points, vectors in ((model, normals), (scene, scene_normals)):
        if points.ndim != 2 or points.shape[1] != 3 or vectors.shape != points.shape:
            raise ValueError("expected Nx3 positions and corresponding Nx3 normals")
        if not np.isfinite(points).all() or not np.isfinite(vectors).all():
            raise ValueError("positions and normals must be finite")
    if initial_pose.shape != (4, 4) or not np.isfinite(initial_pose).all():
        raise ValueError("initial_pose must be a finite 4x4 matrix")
    if (
        K.shape != (3, 3)
        or not np.isfinite(K).all()
        or not np.allclose(K[2], [0, 0, 1])
        or len(shape) != 2
        or min(shape) <= 0
    ):
        raise ValueError("expected pinhole K and a positive (height, width)")

    pose = initial_pose.copy()
    lengths = np.linalg.norm(scene_normals, axis=1)
    valid = lengths > 1e-8
    if valid.sum() < 6 or len(model) < 6:
        return pose
    scene = scene[valid]
    scene_normals = scene_normals[valid] / lengths[valid, None]
    tree = cKDTree(scene)
    for _ in range(iterations):
        points = model @ pose[:3, :3].T + pose[:3, 3]
        if mode != "full":
            facing = np.einsum("ij,ij->i", normals @ pose[:3, :3].T, points) < 0
            points = points[facing & (points[:, 2] > 0)]
            if mode != "normal":
                points = points[_zbuffer(points, K, shape)]
        distances, indexes = tree.query(points, distance_upper_bound=cutoff)
        matched = np.isfinite(distances)
        indexes = np.asarray(indexes)[matched]
        if len(indexes) < 6 or np.unique(indexes).size < 6:
            break
        update = _step(
            points[matched],
            scene[indexes],
            scene_normals[indexes],
            mode in ("tukey", "robust"),
            mode in ("anchor", "robust"),
            cutoff,
        )
        if update is None:
            break
        center, rotation, translation = update
        pose[:3, :3] = rotation @ pose[:3, :3]
        pose[:3, 3] = rotation @ (pose[:3, 3] - center) + center + translation
    return pose
