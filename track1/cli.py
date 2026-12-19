"""Estimate 2D object poses and draw parallel-jaw grasp candidates."""

import argparse
import math
from pathlib import Path

import cv2 as cv
import numpy as np

from .outputs import make_report, plan_output_paths, save_outputs
from .pipeline import analyze_instances, render_results
from .segmentation import (
    refine_instances,
    segment_classical,
    segment_yolo,
    threshold_mask,
)

CLASSICAL_MODES = ("dark", "light", "hsv")


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="input photograph")
    parser.add_argument("--output", type=Path, default=Path("results/pose.png"))
    parser.add_argument(
        "--mask-output", type=Path, help="save the union of accepted instance masks"
    )
    parser.add_argument(
        "--json-output", type=Path, help="save machine-readable poses and grasps"
    )
    parser.add_argument(
        "--instances-dir", type=Path, help="save one lossless PNG mask per object"
    )
    parser.add_argument("--mode", choices=(*CLASSICAL_MODES, "yolo"), default="dark")
    parser.add_argument(
        "--threshold", type=int, choices=range(256), default=128, metavar="0..255"
    )
    parser.add_argument("--hsv-lower", type=int, nargs=3, metavar=("H", "S", "V"))
    parser.add_argument("--hsv-upper", type=int, nargs=3, metavar=("H", "S", "V"))
    parser.add_argument(
        "--hsv-band",
        type=int,
        nargs=6,
        action="append",
        metavar=("H", "S", "V", "H", "S", "V"),
        help="lower then upper HSV bounds; repeat to select multiple colors",
    )
    parser.add_argument(
        "--kernel-size",
        type=int,
        default=3,
        help="odd morphology kernel size (1 disables cleanup)",
    )
    parser.add_argument(
        "--min-area", type=float, default=500, help="minimum foreground pixel count"
    )
    parser.add_argument(
        "--split-touching",
        action="store_true",
        help="try separating touching components with distinct interior regions (grayscale/HSV)",
    )
    parser.add_argument(
        "--min-anisotropy",
        type=float,
        default=1.2,
        help="minimum ratio of PCA eigenvalues",
    )
    parser.add_argument(
        "--padding", type=float, default=10, help="jaw clearance per side in pixels"
    )
    parser.add_argument(
        "--finger-length", type=float, default=30, help="finger length in pixels"
    )
    parser.add_argument(
        "--finger-thickness",
        type=float,
        default=3,
        help="full modeled jaw thickness in pixels, measured outside the inner face",
    )
    yolo = parser.add_argument_group("YOLO instance segmentation")
    yolo.add_argument(
        "--model",
        default="yolo11n-seg.pt",
        help="segmentation weights or official model name",
    )
    yolo.add_argument(
        "--conf", type=float, default=0.25, help="minimum confidence in [0, 1]"
    )
    yolo.add_argument(
        "--classes",
        type=int,
        nargs="+",
        help="restrict predictions to these model class IDs",
    )
    yolo.add_argument("--device", help="Ultralytics device, e.g. cpu")
    yolo.add_argument(
        "--refine",
        choices=CLASSICAL_MODES,
        help="apply a threshold within each YOLO mask",
    )
    yolo.add_argument(
        "--min-retained",
        type=float,
        default=0.6,
        help="minimum retained fraction after refinement",
    )
    return parser


def _validate(parser, args):
    if args.hsv_band is not None:
        if args.hsv_lower is not None or args.hsv_upper is not None:
            parser.error("use either --hsv-band or --hsv-lower/--hsv-upper")
        if args.mode != "hsv" and args.refine != "hsv":
            parser.error("--hsv-band requires --mode hsv or --refine hsv")
    bands = [(values[:3], values[3:]) for values in args.hsv_band or []]
    lower = args.hsv_lower or (0, 0, 0)
    upper = args.hsv_upper or (179, 255, 255)
    for lo, hi in bands or [(lower, upper)]:
        for values in (lo, hi):
            if any(
                not 0 <= value <= limit for value, limit in zip(values, (179, 255, 255))
            ):
                parser.error(
                    "HSV bounds must be in ranges H=0..179, S=0..255, V=0..255"
                )
        if any(left > right for left, right in zip(lo[1:], hi[1:])):
            parser.error("HSV lower S and V must not exceed their upper bounds")
    if args.kernel_size < 1 or args.kernel_size % 2 == 0:
        parser.error("--kernel-size must be a positive odd integer")
    for name, value, minimum in (
        ("--min-area", args.min_area, 0),
        ("--min-anisotropy", args.min_anisotropy, 1),
        ("--padding", args.padding, 0),
    ):
        if not math.isfinite(value) or value < minimum:
            parser.error(f"{name} must be finite and at least {minimum}")
    for name, value in (
        ("--finger-length", args.finger_length),
        ("--finger-thickness", args.finger_thickness),
    ):
        if not math.isfinite(value) or value <= 0:
            parser.error(f"{name} must be finite and positive")
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be in [0, 1]")
    if not 0 < args.min_retained <= 1:
        parser.error("--min-retained must be in (0, 1]")
    if args.classes is not None and any(class_id < 0 for class_id in args.classes):
        parser.error("--classes must contain nonnegative IDs")
    if args.mode != "yolo" and (
        args.refine is not None or args.classes is not None or args.device is not None
    ):
        parser.error("--refine, --classes and --device require --mode yolo")
    if args.mode == "yolo" and args.split_touching:
        parser.error("--split-touching applies to grayscale and HSV, not YOLO")


def _read_image(path):
    data = path.read_bytes()
    image = (
        cv.imdecode(np.frombuffer(data, dtype=np.uint8), cv.IMREAD_COLOR)
        if data
        else None
    )
    if image is None:
        raise ValueError(f"cannot decode image: {path}")
    return image


def _load_yolo(weights):
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError(
            "YOLO dependencies could not be loaded. Install requirements-yolo.txt "
            f"in this Python environment ({error})."
        ) from error
    model = YOLO(weights)
    if model.task != "segment":
        raise ValueError(
            "--model must specify YOLO instance segmentation weights, e.g. yolo11n-seg.pt"
        )
    return model


def _detect(args, image):
    threshold_settings = {"threshold": args.threshold, "kernel_size": args.kernel_size}
    if args.hsv_band is not None:
        threshold_settings["hsv_bands"] = [
            (band[:3], band[3:]) for band in args.hsv_band
        ]
    elif args.mode == "hsv" or args.refine == "hsv":
        threshold_settings.update(
            hsv_lower=args.hsv_lower or (0, 0, 0),
            hsv_upper=args.hsv_upper or (179, 255, 255),
        )
    if args.mode != "yolo":
        threshold_settings["split_touching"] = args.split_touching
        instances = segment_classical(
            image, args.mode, min_area=args.min_area, **threshold_settings
        )
        return instances, threshold_settings

    model = _load_yolo(args.model)
    if args.classes is not None:
        unknown_classes = set(args.classes).difference(model.names)
        if unknown_classes:
            raise ValueError(
                f"--classes contains IDs outside the model vocabulary: {sorted(unknown_classes)}"
            )
    instances = segment_yolo(
        image,
        model,
        confidence=args.conf,
        min_area=args.min_area,
        classes=args.classes,
        device=args.device,
    )
    settings = {
        "model": args.model,
        "conf": args.conf,
        "classes": args.classes,
        "device": args.device,
    }
    if args.refine is not None:
        allowed = threshold_mask(image, args.refine, **threshold_settings)
        instances = refine_instances(
            instances, allowed, min_area=args.min_area, min_retained=args.min_retained
        )
        settings.update(
            threshold_settings, refine=args.refine, min_retained=args.min_retained
        )
    return instances, settings


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    _validate(parser, args)
    try:
        plan_output_paths(
            args.image,
            args.output,
            args.mask_output,
            args.json_output,
            args.instances_dir,
            0,
        )
        image = _read_image(args.image)
        instances, settings = _detect(args, image)
        pose_settings = {
            "min_anisotropy": args.min_anisotropy,
            "padding": args.padding,
            "finger_length": args.finger_length,
            "finger_thickness": args.finger_thickness,
        }
        objects = analyze_instances(instances, **pose_settings)
        overlay, union = render_results(image, objects)
        instance_paths = plan_output_paths(
            args.image,
            args.output,
            args.mask_output,
            args.json_output,
            args.instances_dir,
            len(objects),
        )
        report = None
        if args.json_output is not None:
            settings.update(pose_settings, min_area=args.min_area)
            report = make_report(
                args.image,
                image,
                args.mode,
                settings,
                objects,
                args.json_output,
                instance_paths,
            )
        images = [(args.output, overlay)]
        if args.mask_output is not None:
            images.append((args.mask_output, union))
        images.extend(
            (path, result.instance.mask)
            for path, result in zip(instance_paths, objects)
        )
        save_outputs(images, args.json_output, report)
    except (OSError, ValueError, RuntimeError, cv.error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    print(f"Found {len(objects)} object(s). Saved result to {args.output}")
    if not objects:
        if args.mode == "yolo":
            print("No objects found; check model classes, confidence, or minimum area.")
        else:
            print("No objects found; adjust the threshold, HSV range, or minimum area.")
    return 0
