"""Connect per-object masks to image-plane poses and grasp candidates."""

from dataclasses import dataclass

import numpy as np

from .grasp_check import GraspCheck, check_grasp
from .pose import Grasp2D, Pose2D, compute_grasp, draw_pose, estimate_pose
from .segmentation import InstanceMask


@dataclass
class ObjectResult:
    instance: InstanceMask
    area_px: int
    pose: Pose2D | None
    grasp: Grasp2D | None
    grasp_check: GraspCheck


def analyze_instances(
    instances, *, min_anisotropy=1.2, padding=10, finger_length=30, finger_thickness=3.0
):
    """Keep every detection and expose only grips that pass the 2D screening."""
    instances = tuple(instances)
    occupancy = None
    if len(instances) > 1:
        occupancy = np.zeros(instances[0].mask.shape, dtype=np.int32)
        for instance in instances:
            if instance.mask.shape != occupancy.shape:
                raise ValueError("instance masks must have the same shape")
            np.add(occupancy, instance.mask != 0, out=occupancy)

    objects = []
    for instance in instances:
        pose = estimate_pose(instance.mask, min_anisotropy=min_anisotropy)
        candidate = (
            compute_grasp(pose, padding=padding, finger_length=finger_length)
            if pose
            else None
        )
        neighbors = (
            occupancy > (instance.mask != 0)
            if candidate is not None and occupancy is not None
            else None
        )
        check = check_grasp(
            instance.mask,
            pose,
            candidate,
            neighbor_mask=neighbors,
            finger_thickness=finger_thickness,
        )
        objects.append(
            ObjectResult(
                instance,
                int(np.count_nonzero(instance.mask)),
                pose,
                candidate if check.feasible else None,
                check,
            )
        )
    return objects


def render_results(image, objects):
    """Return an annotated image and the union of the masks behind its detections."""
    overlay = image.copy()
    union = np.zeros(image.shape[:2], dtype=np.uint8)
    for index, result in enumerate(objects, 1):
        instance = result.instance
        np.maximum(union, instance.mask, out=union)
        label = str(index)
        if instance.label is not None:
            label += f" {instance.label}"
        if instance.confidence is not None:
            label += f" {instance.confidence:.2f}"
        draw_pose(overlay, instance.mask, result.pose, result.grasp, label=label)
    return overlay, union
