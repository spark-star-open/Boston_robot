"""Create full-image binary masks using intensity, color, or YOLO instances."""

import math
from dataclasses import dataclass, replace

import cv2 as cv
import numpy as np


@dataclass
class InstanceMask:
    """One instance represented by a full-frame uint8 mask with values 0 and 255."""

    mask: np.ndarray
    label: str | None = None
    confidence: float | None = None
    class_id: int | None = None


def _image_shape(image):
    if (
        image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
        or not image.size
    ):
        raise ValueError("segmentation expects a nonempty uint8 BGR image")
    return image.shape[:2]


def _validate_min_area(min_area):
    if not math.isfinite(min_area) or min_area < 0:
        raise ValueError("minimum foreground area must be finite and nonnegative")


def _hsv_band(hsv, lower, upper):
    for values in (lower, upper):
        if len(values) != 3 or any(
            not isinstance(value, (int, np.integer)) or not 0 <= value <= limit
            for value, limit in zip(values, (179, 255, 255))
        ):
            raise ValueError(
                "HSV bounds must be integers in ranges H=0..179, S=0..255, V=0..255"
            )
    low_h, low_s, low_v = map(int, lower)
    high_h, high_s, high_v = map(int, upper)
    if low_s > high_s or low_v > high_v:
        raise ValueError("HSV lower S and V must not exceed their upper bounds")
    if low_h <= high_h:
        return cv.inRange(hsv, (low_h, low_s, low_v), (high_h, high_s, high_v))
    high_hues = cv.inRange(hsv, (low_h, low_s, low_v), (179, high_s, high_v))
    low_hues = cv.inRange(hsv, (0, low_s, low_v), (high_h, high_s, high_v))
    return cv.bitwise_or(high_hues, low_hues)


def threshold_mask(
    image,
    mode,
    *,
    threshold=128,
    hsv_lower=(0, 0, 0),
    hsv_upper=(179, 255, 255),
    hsv_bands=None,
    kernel_size=3,
):
    """Threshold one image and optionally clean the union of its matching pixels."""
    shape = _image_shape(image)
    if (
        not isinstance(kernel_size, (int, np.integer))
        or kernel_size < 1
        or kernel_size % 2 == 0
    ):
        raise ValueError("kernel size must be a positive odd integer")
    if mode == "hsv":
        hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
        if hsv_bands is None:
            mask = _hsv_band(hsv, hsv_lower, hsv_upper)
        else:
            mask = np.zeros(shape, dtype=np.uint8)
            for lower, upper in hsv_bands:
                cv.bitwise_or(mask, _hsv_band(hsv, lower, upper), dst=mask)
    elif mode in ("dark", "light"):
        if not math.isfinite(threshold) or not 0 <= threshold <= 255:
            raise ValueError("grayscale threshold must be in [0, 255]")
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        flag = cv.THRESH_BINARY_INV if mode == "dark" else cv.THRESH_BINARY
        _, mask = cv.threshold(gray, threshold, 255, flag)
    else:
        raise ValueError(f"unknown threshold mode: {mode}")
    if kernel_size == 1:
        return mask
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
    return cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)


def segment_classical(
    image,
    mode,
    *,
    threshold=128,
    hsv_lower=(0, 0, 0),
    hsv_upper=(179, 255, 255),
    hsv_bands=None,
    kernel_size=3,
    min_area=500,
    split_touching=False,
):
    """Extract 8-connected foreground instances, optionally splitting narrow contacts."""
    _validate_min_area(min_area)
    mask = threshold_mask(
        image,
        mode,
        threshold=threshold,
        hsv_lower=hsv_lower,
        hsv_upper=hsv_upper,
        hsv_bands=hsv_bands,
        kernel_size=kernel_size,
    )
    count, components, stats, _ = cv.connectedComponentsWithStats(mask, connectivity=8)
    identifiers = [
        index for index in range(1, count) if stats[index, cv.CC_STAT_AREA] >= min_area
    ]
    identifiers.sort(
        key=lambda index: (
            -int(stats[index, cv.CC_STAT_AREA]),
            stats[index, cv.CC_STAT_TOP],
            stats[index, cv.CC_STAT_LEFT],
            index,
        )
    )
    if split_touching:
        return _split_components(components, stats, identifiers, min_area)
    return [
        InstanceMask((components == index).astype(np.uint8) * 255)
        for index in identifiers
    ]


def _split_components(components, stats, identifiers, min_area):
    pieces = []
    for index in identifiers:
        left, top, width, height, area = map(int, stats[index])
        slices = (slice(top, top + height), slice(left, left + width))
        region = (components[slices] == index).astype(np.uint8)
        children = _split_region(region, min_area) if area >= 2 * min_area else [region]
        for child in children:
            x, y, _, _ = cv.boundingRect(child)
            binary = np.zeros(components.shape, dtype=np.uint8)
            binary[slices] = child * 255
            order = (-int(np.count_nonzero(child)), top + y, left + x)
            pieces.append((order, InstanceMask(binary)))
    return [instance for _, instance in sorted(pieces, key=lambda piece: piece[0])]


def _split_region(region, min_area):
    # Include the exterior when a component fills its bounding box or touches
    # an image edge. Distance peaks measure foreground thickness in pixels.
    padded = cv.copyMakeBorder(region, 1, 1, 1, 1, cv.BORDER_CONSTANT, value=0)
    distance = cv.distanceTransform(padded, cv.DIST_L2, cv.DIST_MASK_PRECISE)[
        1:-1, 1:-1
    ]
    peak = float(distance.max())
    foreground = region != 0
    for fraction in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        level = peak * fraction
        core = (distance > level).astype(np.uint8)
        count, seeds = cv.connectedComponents(core, connectivity=8)
        if count < 3:
            continue
        heights = np.zeros(count, dtype=distance.dtype)
        np.maximum.at(heights, seeds, distance)
        # A narrow contact must separate deeper cores. Require an absolute
        # margin to ignore pixel-scale irregularities and a relative margin
        # to reject gentle thickness changes in larger silhouettes.
        if np.any(heights[1:] < level + max(1.5, 0.4 * level)):
            continue

        _, nearest = cv.distanceTransformWithLabels(
            1 - core, cv.DIST_L2, cv.DIST_MASK_5, labelType=cv.DIST_LABEL_CCOMP
        )
        labels = nearest[foreground]
        areas = np.bincount(labels, minlength=count)
        if areas.size != count or areas[0] or np.any(areas[1:] < max(1, min_area)):
            continue
        children = [
            (foreground & (nearest == index)).astype(np.uint8)
            for index in range(1, count)
        ]
        # Reject nearest-core partitions cutting a winding component into
        # disconnected pieces. The fallback preserves the entire component.
        if all(
            cv.connectedComponents(child, connectivity=8)[0] == 2 for child in children
        ):
            return children
    return [region]


def _numpy(data):
    return data.cpu().numpy() if hasattr(data, "cpu") else np.asarray(data)


def segment_yolo(
    image, model, *, confidence=0.25, min_area=500, classes=None, device=None
):
    """Use YOLO's original-size masks and keep metadata paired with each instance."""
    shape = _image_shape(image)
    _validate_min_area(min_area)
    if not 0 <= confidence <= 1:
        raise ValueError("YOLO confidence must be in [0, 1]")
    predictions = model.predict(
        image,
        conf=confidence,
        retina_masks=True,
        verbose=False,
        classes=classes,
        device=device,
    )
    if len(predictions) != 1:
        raise ValueError("YOLO must return one prediction result for one image")
    prediction = predictions[0]
    if prediction.masks is None:
        if prediction.boxes is not None and _numpy(prediction.boxes.conf).size:
            raise ValueError("YOLO returned boxes without instance masks")
        return []
    masks = _numpy(prediction.masks.data)
    if masks.ndim != 3 or masks.shape[1:] != shape:
        raise ValueError(
            f"YOLO masks must have shape (N, {shape[0]}, {shape[1]}), got {masks.shape}"
        )
    if masks.dtype.kind not in "buif":
        raise ValueError("YOLO masks must contain boolean or real numeric values")
    if prediction.boxes is None:
        raise ValueError("YOLO mask metadata is missing")
    confidences = _numpy(prediction.boxes.conf)
    class_ids = _numpy(prediction.boxes.cls)
    if confidences.shape != (len(masks),) or class_ids.shape != (len(masks),):
        raise ValueError(
            "YOLO mask count does not match the class IDs and confidence scores"
        )
    if confidences.dtype.kind not in "uif" or class_ids.dtype.kind not in "uif":
        raise ValueError(
            "YOLO class IDs and confidence scores must be real numeric values"
        )

    instances = []
    for mask, score, class_value in zip(masks, confidences, class_ids):
        if not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("YOLO returned an invalid confidence score")
        if (
            not np.isfinite(class_value)
            or class_value < 0
            or int(class_value) != class_value
        ):
            raise ValueError("YOLO returned an invalid class ID")
        class_id = int(class_value)
        try:
            label = str(prediction.names[class_id])
        except (KeyError, IndexError) as error:
            raise ValueError(
                f"YOLO result has no name for class ID {class_id}"
            ) from error
        if np.issubdtype(mask.dtype, np.floating) and not np.isfinite(mask).all():
            raise ValueError("YOLO returned nonfinite mask values")
        foreground = mask > 0.5
        area = np.count_nonzero(foreground)
        if area and area >= min_area:
            instances.append(
                InstanceMask(
                    foreground.astype(np.uint8) * 255, label, float(score), class_id
                )
            )
    return instances


def refine_instances(instances, allowed_mask, *, min_area=500, min_retained=0.6):
    """Intersect each instance with a threshold mask, falling back for small or split results."""
    _validate_min_area(min_area)
    if not 0 < min_retained <= 1:
        raise ValueError("the minimum retained fraction must be in (0, 1]")
    if allowed_mask.ndim != 2 or not allowed_mask.size:
        raise ValueError("refinement needs a nonempty 2D threshold mask")
    allowed = allowed_mask != 0
    refined = []
    for instance in instances:
        if instance.mask.shape != allowed.shape:
            raise ValueError("instance and refinement mask shapes must match")
        intersection = np.logical_and(instance.mask, allowed).astype(np.uint8) * 255
        retained = np.count_nonzero(intersection)
        original = np.count_nonzero(instance.mask)
        if 0 < retained < original and retained >= max(
            min_area, original * min_retained
        ):
            count, _ = cv.connectedComponents(intersection, connectivity=8)
            if count == 2:
                refined.append(replace(instance, mask=intersection))
                continue
        refined.append(instance)
    return refined
