"""Write inspectable Track 1 results and machine-readable instance masks."""

import json
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2 as cv


def plan_output_paths(source, output, mask_output, json_output, instances_dir, count):
    prefix = json_output.stem if json_output is not None else source.stem
    instance_paths = (
        [instances_dir / f"{prefix}_{index:03d}.png" for index in range(1, count + 1)]
        if instances_dir is not None
        else []
    )
    paths = [
        path
        for path in (output, mask_output, json_output, *instance_paths)
        if path is not None
    ]
    resolved = [path.resolve() for path in paths]
    if source.resolve() in resolved or len(set(resolved)) != len(resolved):
        raise ValueError("the input and each output must use distinct paths")
    if instances_dir is not None:
        folder = instances_dir.resolve()
        for directory in (folder, *folder.parents):
            if directory in resolved or (directory.exists() and not directory.is_dir()):
                raise ValueError(
                    f"instance mask folder must be a directory: {directory}"
                )
    for path in resolved:
        if path.exists() and not path.is_file():
            raise ValueError(f"output must be a file: {path}")
        for parent in path.parents:
            if parent in resolved or (parent.exists() and not parent.is_dir()):
                raise ValueError(f"output parent must be a directory: {parent}")
    return instance_paths


def make_report(source, image, mode, settings, objects, json_output, instance_paths):
    height, width = image.shape[:2]
    records = []
    for index, result in enumerate(objects, 1):
        instance = result.instance
        mask_path = None
        if instance_paths:
            mask_path = Path(
                os.path.relpath(instance_paths[index - 1], json_output.parent)
            ).as_posix()
        records.append(
            {
                "id": index,
                "label": instance.label,
                "class_id": instance.class_id,
                "confidence": instance.confidence,
                "area_px": result.area_px,
                "mask_path": mask_path,
                "pose": asdict(result.pose) if result.pose is not None else None,
                "grasp": asdict(result.grasp) if result.grasp is not None else None,
                "grasp_check": asdict(result.grasp_check),
            }
        )
    return {
        "schema_version": 1,
        "image": {"path": str(source), "width": width, "height": height},
        "mode": mode,
        "settings": settings,
        "objects": records,
    }


def save_outputs(images, json_output, report):
    """Stage outputs beside their destinations and publish the JSON last."""
    staged = []
    try:
        for path, data in images:
            try:
                success, encoded = cv.imencode(path.suffix.lower(), data)
            except cv.error as error:
                raise ValueError(
                    f"cannot encode image for {path}: {error.err}"
                ) from error
            if not success:
                raise ValueError(f"cannot encode image for {path}")
            _stage(staged, path, encoded.tobytes())
        if json_output is not None:
            payload = (
                json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            )
            _stage(staged, json_output, payload.encode("utf-8"))
        for temporary, path in staged:
            temporary.replace(path)
    finally:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)


def _stage(staged, path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".track1-", delete=False) as file:
        staged.append((Path(file.name), path))
        file.write(content)
