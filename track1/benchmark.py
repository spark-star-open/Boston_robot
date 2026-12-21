"""Score fixed classical segmentation profiles on one dataset split."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from .cli import main as track1_main
from .evaluation import evaluate, read_report

SPLITS = ("tune", "test")
COUNTS = ("true_positives", "false_positives", "false_negatives")


@dataclass(frozen=True)
class Scene:
    scene_id: str
    group: str
    split: str
    condition: str
    source: str | None
    image: Path
    ground_truth: Path
    image_sha256: str


def _name(value, field):
    if (
        not isinstance(value, str)
        or re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", value) is None
    ):
        raise ValueError(
            f"{field} must be a name made of letters, numbers, hyphens or underscores"
        )
    return value


def _path(root, value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing {field} path")
    return (root / value).resolve()


def read_scenes(manifest):
    """Validate group disjointness and exact duplicates before scoring either split."""
    manifest = Path(manifest)
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("scenes"), list):
        raise TypeError("scene manifest must contain a scenes array")
    scenes = []
    ids = set()
    groups = {}
    images = {}
    for entry in data["scenes"]:
        if not isinstance(entry, dict):
            raise TypeError("each scene must be an object")
        scene_id = _name(entry.get("id"), "scene ID")
        group = _name(entry.get("group"), "scene group")
        split, condition = entry.get("split"), entry.get("condition")
        if (
            split not in SPLITS
            or not isinstance(condition, str)
            or not condition.strip()
        ):
            raise ValueError(f"scene {scene_id} needs split tune/test and a condition")
        source = entry.get("source")
        if source is not None and (not isinstance(source, str) or not source.strip()):
            raise ValueError(f"scene {scene_id} needs a text source when specified")
        if scene_id.casefold() in ids:
            raise ValueError(f"duplicate scene ID: {scene_id}")
        if groups.setdefault(group.casefold(), split) != split:
            raise ValueError(f"scene group spans tune and test: {group}")
        image = _path(manifest.parent, entry.get("image"), "image")
        ground_truth = _path(manifest.parent, entry.get("ground_truth"), "ground_truth")
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        if images.setdefault(digest, split) != split:
            raise ValueError(f"identical image appears in tune and test: {image}")
        ids.add(scene_id.casefold())
        scenes.append(
            Scene(
                scene_id, group, split, condition, source, image, ground_truth, digest
            )
        )
    return scenes


def _profile_args(profile):
    fields = {
        "mode",
        "threshold",
        "kernel_size",
        "min_area",
        "hsv_bands",
        "split_touching",
    }
    if not isinstance(profile, dict) or set(profile) - fields:
        raise ValueError("profile contains unsupported settings")
    mode = profile.get("mode")
    if mode not in {"dark", "light", "hsv"}:
        raise ValueError("benchmark profile mode must be dark, light or hsv")
    args = ["--mode", mode]
    for key in ("threshold", "kernel_size", "min_area"):
        if key in profile:
            args.extend(("--" + key.replace("_", "-"), str(profile[key])))
    split = profile.get("split_touching", False)
    if type(split) is not bool:
        raise TypeError("split_touching must be true or false")
    if split:
        args.append("--split-touching")
    bands = profile.get("hsv_bands", [])
    if not isinstance(bands, list) or (mode == "hsv") != bool(bands):
        raise ValueError("only HSV profiles must include hsv_bands")
    for band in bands:
        if (
            not isinstance(band, list)
            or len(band) != 6
            or any(type(v) is not int for v in band)
        ):
            raise ValueError("each HSV band must contain six integers")
        args.extend(("--hsv-band", *map(str, band)))
    return args


def _read_profiles(path):
    raw = path.read_bytes()
    data = json.loads(raw)
    profiles = data.get("profiles") if isinstance(data, dict) else None
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError("profile file must contain a nonempty profiles object")
    if len({key.casefold() for key in profiles}) != len(profiles):
        raise ValueError("profile names must be unique regardless of case")
    if any(key.casefold().endswith("_metrics") for key in profiles):
        raise ValueError("profile names cannot end with _metrics")
    arguments = {
        _name(name, "profile name"): _profile_args(profile)
        for name, profile in profiles.items()
    }
    return profiles, arguments, hashlib.sha256(raw).hexdigest()


def _write(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _aggregate(scores):
    summary = {count: sum(score[count] for score in scores) for count in COUNTS}
    matches = [match for score in scores for match in score["matches"]]
    for source, target in (
        ("iou", "mean_iou"),
        ("center_error_px", "mean_center_error_px"),
        ("angle_error_deg", "mean_angle_error_deg"),
    ):
        values = [match[source] for match in matches if match[source] is not None]
        summary[target] = mean(values) if values else None
        summary[f"{source}_sample_count"] = len(values)
    return summary


def _run(scenes, profiles, arguments, digest, split, output_dir, iou_threshold):
    selected = [scene for scene in scenes if scene.split == split]
    if not selected:
        raise ValueError(f"manifest has no {split} scenes")
    root = output_dir / split
    root.mkdir(parents=True, exist_ok=True)
    rows, totals = [], defaultdict(list)
    for scene in selected:
        folder = root / scene.scene_id
        shape, truth = read_report(scene.ground_truth, derive_pose=True)
        for profile, args in arguments.items():
            report = folder / f"{profile}.json"
            track1_main(
                [
                    str(scene.image),
                    *args,
                    "--output",
                    str(report.with_suffix(".png")),
                    "--json-output",
                    str(report),
                    "--instances-dir",
                    str(folder / "instances"),
                ]
            )
            prediction_shape, prediction = read_report(report)
            if shape != prediction_shape:
                raise ValueError(
                    f"ground truth image shape differs for {scene.scene_id}"
                )
            metrics = evaluate(truth, prediction, iou_threshold=iou_threshold)
            metrics_path = folder / f"{profile}_metrics.json"
            _write(metrics_path, metrics)
            totals[profile].append(metrics)
            rows.append(
                {
                    "scene": scene.scene_id,
                    "group": scene.group,
                    "condition": scene.condition,
                    "source": scene.source,
                    "image_sha256": scene.image_sha256,
                    "profile": profile,
                    "metrics_path": metrics_path.relative_to(root).as_posix(),
                    **_aggregate([metrics]),
                }
            )
    summary = {
        "split": split,
        "iou_threshold": iou_threshold,
        "profiles_sha256": digest,
        "profiles": profiles,
        "totals_by_profile": {
            name: _aggregate(scores) for name, scores in totals.items()
        },
        "scenes": rows,
    }
    _write(root / "summary.json", summary)
    print(
        f"Scored {len(selected)} {split} scenes with {len(profiles)} profiles. Saved {root / 'summary.json'}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--profiles",
        type=Path,
        default=Path(__file__).resolve().parent / "benchmarks" / "profiles.json",
    )
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/track1_v2/benchmark")
    )
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument(
        "--expect-profiles-sha256",
        help="require the exact profile hash recorded during tuning",
    )
    args = parser.parse_args(argv)
    if not 0 < args.iou_threshold <= 1:
        parser.error("--iou-threshold must be in (0, 1]")
    try:
        scenes = read_scenes(args.manifest)
        profiles, arguments, digest = _read_profiles(args.profiles)
        if (
            args.expect_profiles_sha256 is not None
            and args.expect_profiles_sha256.lower() != digest
        ):
            raise ValueError(
                "profile SHA-256 differs from the frozen tuning configuration"
            )
        _run(
            scenes,
            profiles,
            arguments,
            digest,
            args.split,
            args.output_dir,
            args.iou_threshold,
        )
    except (OSError, ValueError, TypeError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
