"""Use external depth evidence in the partial-view ICP normal equations.

All depths and distances are in mm. No reference poses or object labels enter
the solver. The caller supplies a target cloud, a visible target mask, and the
full registered depth image, including other objects and background.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .visibility import _step, _zbuffer, refine_visible


def _tolerance(diameter, iteration):
    """Tighten from twice the verifier tolerance to half over 20 global steps."""
    base = min(6.0, max(3.0, 0.04 * diameter))
    return base * (2.0 - 1.5 * min(iteration, 19) / 19.0)


def _depth_evidence(points, K, depth, mask):
    """Sample already z-buffered points on the same pixels used for culling."""
    projected = points @ K.T
    x, y = np.rint(projected[:, :2] / projected[:, 2:3]).astype(np.intp).T
    observed = depth[y, x]
    valid = np.isfinite(observed) & (observed > 0)
    dz = np.zeros(len(points))
    np.subtract(points[:, 2], observed, out=dz, where=valid)
    return dz, mask[y, x] > 0


def _depth_step(
    points, matched, target, normals, dz, inside, tau, strength, cutoff, robust
):
    """Apply external visibility weights, then add one-sided free-space rows.

    With z = model Z minus observed Z, outside the mask and z > tau, use
    (1-strength) + strength * tau/z. Inside the mask a closer return is a
    target observation and should still guide the ordinary ICP update.

    For z < -tau the model intrudes into observed free space. Linearize the
    hinge max(0, -z-tau) at fixed pixels, limiting its correction to cutoff.
    A background return gives weaker directional evidence than the target.
    Total extra weight cannot exceed 10% of the matched weight at strength 1.
    """
    source = points[matched]
    occluded = (dz > tau) & ~inside & matched
    conflict = dz < -tau
    if not occluded.any() and not conflict.any():
        return _step(source, target, normals, robust, robust, cutoff)

    delta = target - source
    residual = np.einsum("ij,ij->i", delta, normals)
    if robust:
        # Preserve the baseline Tukey weights and its 0.05 sliding constraint.
        scale = np.clip(
            4.685 * 1.4826 * np.median(np.abs(residual)), 0.35 * cutoff, cutoff
        )
        weights = np.maximum(0.0, 1.0 - (residual / scale) ** 2) ** 2
        if np.count_nonzero(weights) < 6:
            return None
    else:
        weights = np.ones(len(source))
    if occluded.any():
        weights[occluded[matched]] *= (1 - strength) + strength * tau / dz[occluded]
    mass = weights.sum()
    if mass <= np.finfo(float).eps:
        return None

    center = weights @ source / mass
    centered = source - center
    jacobian = np.column_stack((np.cross(centered, normals), normals))
    weighted = jacobian.T * weights
    gram = weighted @ jacobian
    rhs = weighted @ residual
    if robust:
        covariance = centered.T @ (centered * weights[:, None])
        gram[:3, :3] += 0.05 * (np.trace(covariance) * np.eye(3) - covariance)
        gram[3:, 3:] += 0.05 * mass * np.eye(3)
        rhs[:3] += 0.05 * (weights @ np.cross(centered, delta))
        rhs[3:] += 0.05 * (weights @ delta)

    # Include unmatched front-layer samples too. A conflict can exist where
    # the masked cloud has no neighbour, but never initiates ICP by itself.
    if conflict.any():
        free = points[conflict] - center
        error = np.minimum(-dz[conflict] - tau, cutoff)
        weight = np.where(inside[conflict], 1.0, 0.25)
        weight *= 0.1 * strength * min(1.0, mass / len(free))
        # dZ/d(omega,t) = [y, -x, 0, 0, 0, 1] about the same centroid.
        rows = np.zeros((len(free), 6))
        rows[:, 0], rows[:, 1], rows[:, 5] = free[:, 1], -free[:, 0], 1.0
        weighted = rows.T * weight
        gram += weighted @ rows
        rhs += weighted @ error

    # Same minimum-norm solve, convergence check and step caps as _step.
    step = np.linalg.lstsq(gram, rhs, rcond=1e-10)[0]
    angle, shift = np.linalg.norm(step[:3]), np.linalg.norm(step[3:])
    if angle < 1e-5 and shift < 1e-3:
        return None
    step /= max(1.0, angle / 0.15, shift / (0.5 * cutoff))
    return center, Rotation.from_rotvec(step[:3]).as_matrix(), step[3:]


def refine_occluded(
    model,
    normals,
    scene,
    scene_normals,
    initial_pose,
    K,
    shape,
    mode,
    *,
    depth,
    mask,
    diameter,
    iterations=20,
    cutoff=5.0,
    strength=1.0,
    start_iteration=0,
    effect="both",
):
    """Refine a model-to-camera pose with external occlusion evidence.

    Supply model points with outward normals, target points with scene normals,
    a 4x4 initial pose, camera intrinsics, (height, width), and mode 'zbuf' or
    'robust'. Use unmasked depth in mm and a registered binary mask. Invalid
    or nonpositive depths provide no evidence. strength=0 uses the original
    solver exactly. By default strength=1 applies both effects at full weight.
    For ablation use rear (occluder downweighting), front (free-space
    constraint), inside (mask pixels) or outside (non-mask pixels).

    iterations counts steps in this call. To continue after three baseline
    updates, pass that pose, iterations=17 and start_iteration=3. The latter
    offsets the annealing schedule without repeating the first three steps.
    """
    if effect not in ("both", "rear", "front", "inside", "outside"):
        raise ValueError("Unsupported depth ablation")
    if mode not in ("zbuf", "robust"):
        raise ValueError("mode must be zbuf or robust")
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("strength must be in [0, 1]")
    if not np.isfinite(diameter) or diameter <= 0:
        raise ValueError("diameter must be positive and finite")
    if (
        not isinstance(start_iteration, (int, np.integer))
        or start_iteration < 0
        or not isinstance(iterations, (int, np.integer))
        or iterations < 1
    ):
        raise ValueError("expected nonnegative start_iteration and positive iterations")
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("cutoff must be positive and finite")
    depth, mask = np.asarray(depth), np.asarray(mask)
    if (
        depth.ndim != 2
        or depth.shape != tuple(shape)
        or min(depth.shape) < 1
        or mask.shape != depth.shape
        or depth.dtype.kind not in "iuf"
        or mask.dtype.kind not in "biuf"
    ):
        raise ValueError("depth and mask must be numeric arrays of the given 2D shape")
    if strength == 0:
        return refine_visible(
            model,
            normals,
            scene,
            scene_normals,
            initial_pose,
            K,
            shape,
            mode,
            iterations=iterations,
            cutoff=cutoff,
        )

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
    ):
        raise ValueError("expected pinhole K")
    pose = initial_pose.copy()
    lengths = np.linalg.norm(scene_normals, axis=1)
    valid = lengths > 1e-8
    if valid.sum() < 6 or len(model) < 6:
        return pose
    scene = scene[valid]
    scene_normals = scene_normals[valid] / lengths[valid, None]
    tree = cKDTree(scene)
    robust = mode == "robust"
    iteration = int(start_iteration)
    end = iteration + int(iterations)
    last_tau = _tolerance(diameter, end - 1)
    while iteration < end:
        points = model @ pose[:3, :3].T + pose[:3, 3]
        facing = np.einsum("ij,ij->i", normals @ pose[:3, :3].T, points) < 0
        points = points[facing & (points[:, 2] > 0)]
        points = points[_zbuffer(points, K, shape)]
        distances, indexes = tree.query(points, distance_upper_bound=cutoff)
        matched = np.isfinite(distances)
        indexes = np.asarray(indexes)[matched]
        if len(indexes) < 6 or np.unique(indexes).size < 6:
            break
        dz, inside = _depth_evidence(points, K, depth, mask)
        if effect == "rear":
            np.maximum(dz, 0, out=dz)
        elif effect == "front":
            np.minimum(dz, 0, out=dz)
        elif effect == "inside":
            dz[~inside] = 0
        elif effect == "outside":
            dz[inside] = 0
        target = scene[indexes]
        target_normals = scene_normals[indexes]
        # No motion at the current tolerance need not imply convergence at
        # a tighter one. Reuse the same correspondences until the pose moves.
        while True:
            tau = _tolerance(diameter, iteration)
            iteration += 1
            update = _depth_step(
                points,
                matched,
                target,
                target_normals,
                dz,
                inside,
                tau,
                strength,
                cutoff,
                robust,
            )
            if update is not None:
                break
            if (
                iteration >= end
                or tau <= last_tau
                or not np.any((dz < -last_tau) | ((dz > last_tau) & ~inside & matched))
            ):
                return pose
        center, rotation, translation = update
        pose[:3, :3] = rotation @ pose[:3, :3]
        pose[:3, 3] = rotation @ (pose[:3, 3] - center) + center + translation
    return pose
