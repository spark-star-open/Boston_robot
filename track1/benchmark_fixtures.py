"""Render fixed-geometry Track 1 tests and register the earlier tuning photos."""

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np

from .outputs import save_outputs

WIDTH, HEIGHT = 640, 420
GREEN = (47, 145, 55)
DARK = (39, 44, 49)


@dataclass(frozen=True)
class Object:
    name: str
    center: tuple[int, int]
    radii: tuple[int, int]
    angle: float
    bgr: tuple[int, int, int]


@dataclass(frozen=True)
class Fixture:
    scene_id: str
    group: str
    condition: str
    objects: tuple[Object, ...]
    exposure: float = 1.0


def _fixtures():
    lighting_objects = (
        Object("green_oval", (226, 130), (65, 24), 24, GREEN),
        Object("dark_oval", (422, 281), (70, 28), 146, DARK),
    )
    touching = (
        Object("left_oval", (260, 201), (43, 23), 0, (39, 106, 45)),
        Object("right_oval", (338, 201), (43, 24), 0, (39, 106, 45)),
    )
    return (
        Fixture("lighting_bright", "fixed_layout_lighting", "bright", lighting_objects),
        Fixture("lighting_dim", "fixed_layout_lighting", "dim", lighting_objects, 0.65),
        Fixture(
            "small_objects",
            "small_layout",
            "small_objects",
            (
                Object("small_green", (105, 128), (9, 5), 24, (45, 120, 54)),
                Object("small_dark", (242, 102), (14, 8), 63, DARK),
                Object("small_gray", (399, 218), (21, 10), 151, (111, 117, 119)),
                Object("large_dark", (272, 279), (59, 21), 19, DARK),
            ),
        ),
        Fixture("touching_same_color", "same_color_contact", "touching", touching),
        Fixture(
            "touching_different_color",
            "different_color_contact",
            "touching",
            (
                Object("dark_oval", (260, 201), (43, 23), 0, DARK),
                Object("green_oval", (338, 201), (43, 24), 0, (39, 111, 45)),
            ),
        ),
        Fixture(
            "occlusion",
            "occlusion_layout",
            "occlusion",
            (
                Object("green_under", (321, 207), (109, 20), 10, (37, 106, 42)),
                Object("dark_over", (335, 207), (77, 24), 83, DARK),
            ),
        ),
        Fixture(
            "border_clutter",
            "border_layout",
            "border_clutter",
            (
                Object("near_border", (98, 13), (72, 10), 0, DARK),
                Object("upper_neighbor", (421, 177), (71, 9), 0, (42, 115, 51)),
                Object("lower_neighbor", (421, 203), (75, 11), 0, DARK),
            ),
        ),
    )


def _silhouette(obj):
    mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    cv.ellipse(mask, obj.center, obj.radii, obj.angle, 0, 360, 255, cv.FILLED)
    return mask


def _render(fixture):
    """Paint full objects back-to-front on a gradient with soft, shifted shadows."""
    y, x = np.indices((HEIGHT, WIDTH), dtype=np.float32)
    rng = np.random.default_rng(41824)
    background = (
        213
        + 12 * (x / WIDTH - 0.5)
        - 8 * (y / HEIGHT - 0.5)
        + 2 * np.sin((x + y) * 0.031)
        + rng.normal(0, 0.45, (HEIGHT, WIDTH))
    )
    full_masks = tuple(_silhouette(obj) for obj in fixture.objects)
    shadow = np.maximum.reduce(full_masks)
    offset = np.array([[1, 0, 7], [0, 1, 9]], dtype=np.float32)
    shadow = cv.warpAffine(shadow, offset, (WIDTH, HEIGHT))
    background -= cv.GaussianBlur(shadow, (0, 0), 7).astype(float) * (17 / 255)
    frame = background[:, :, None] * np.array((0.98, 1.0, 1.025))
    sheen = (1.0 + 0.027 * np.sin(x * 0.047 + y * 0.063))[:, :, None]
    for obj, mask in zip(fixture.objects, full_masks, strict=True):
        inside = mask != 0
        frame[inside] = sheen[inside] * obj.bgr
    frame = np.rint(np.clip(frame * fixture.exposure, 0, 255)).astype(np.uint8)

    # Erase covered pixels from references in the same z-order used by the renderer.
    visible_masks = []
    covered = np.zeros((HEIGHT, WIDTH), dtype=bool)
    for mask in reversed(full_masks):
        foreground = mask != 0
        visible_masks.append((foreground & ~covered).astype(np.uint8) * 255)
        covered |= foreground
    return frame, tuple(reversed(visible_masks))


def _save_fixture(output_dir, fixture):
    frame, masks = _render(fixture)
    directory = output_dir / fixture.scene_id
    image_path = directory / "image.png"
    truth_path = directory / "ground_truth.json"
    objects = []
    images = [(image_path, frame)]
    for index, (obj, mask) in enumerate(zip(fixture.objects, masks, strict=True), 1):
        mask_path = directory / f"mask_{index}.png"
        images.append((mask_path, mask))
        y, x = np.nonzero(mask)
        objects.append(
            {
                "id": index,
                "label": obj.name,
                "mask_path": mask_path.name,
                "pose": {
                    "center": [float(x.mean()), float(y.mean())],
                    "angle_deg": obj.angle % 180
                    if obj.radii[0] > obj.radii[1]
                    else None,
                },
            }
        )
    save_outputs(
        images,
        truth_path,
        {
            "source": "synthetic",
            "image": {"path": image_path.name, "width": WIDTH, "height": HEIGHT},
            "objects": objects,
        },
    )
    return {
        "id": fixture.scene_id,
        "group": fixture.group,
        "split": "test",
        "source": "synthetic",
        "condition": fixture.condition,
        "image": image_path.relative_to(output_dir).as_posix(),
        "ground_truth": truth_path.relative_to(output_dir).as_posix(),
    }


def generate(output_dir: Path) -> Path:
    """Produce a scene list with source-separated tuning and controlled test frames."""
    output_dir = output_dir.resolve()
    tabletop = Path(__file__).resolve().parents[1] / "images" / "tabletop"
    scenes = [
        {
            "id": f"legacy_{name}",
            "group": "legacy_tabletop",
            "split": "tune",
            "source": "photograph",
            "condition": name,
            "image": Path(
                os.path.relpath(tabletop / f"{name}.jpg", output_dir)
            ).as_posix(),
            "ground_truth": Path(
                os.path.relpath(tabletop / "ground_truth" / f"{name}.json", output_dir)
            ).as_posix(),
        }
        for name in ("light", "dark")
    ]
    scenes.extend(_save_fixture(output_dir, fixture) for fixture in _fixtures())
    manifest = output_dir / "scenes.json"
    save_outputs([], manifest, {"scenes": scenes})
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/track1_v2/fixtures")
    )
    args = parser.parse_args(argv)
    try:
        manifest = generate(args.output_dir)
    except (OSError, ValueError, cv.error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Scene manifest: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
