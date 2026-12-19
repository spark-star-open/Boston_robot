"""Synthetic observation-only checks for external-occlusion refinement."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ppf_icp.occlusion import _tolerance, refine_occluded
from ppf_icp.visibility import refine_visible

SHAPE = (120, 180)
K = np.array([[600.0, 0, 90], [0, 600, 60], [0, 0, 1]])
GRID = np.array([[x, y, 0.0] for y in range(-16, 17, 8) for x in range(-16, 17, 8)])
FRONT = np.tile([0.0, 0.0, -1.0], (len(GRID), 1))
POSE = np.eye(4)
POSE[2, 3] = 600
SCENE = GRID + POSE[:3, 3]
MODES = ("zbuf", "robust")


def _inputs(**options):
    return {
        "model": GRID.copy(),
        "normals": FRONT.copy(),
        "scene": SCENE.copy(),
        "scene_normals": FRONT.copy(),
        "initial_pose": POSE.copy(),
        "K": K.copy(),
        "shape": SHAPE,
        "mode": "zbuf",
        "depth": np.full(SHAPE, 600.0),
        "mask": np.ones(SHAPE, dtype=bool),
        "diameter": 100.0,
    } | options


def _baseline(args, steps=20):
    return refine_visible(
        args["model"],
        args["normals"],
        args["scene"],
        args["scene_normals"],
        args["initial_pose"],
        args["K"],
        args["shape"],
        args["mode"],
        iterations=steps,
    )


def _tilted(mode):
    rng = np.random.default_rng(38)
    args = _inputs(mode=mode)
    args["model"][:, 2] = rng.uniform(-1, 1, len(GRID))
    args["normals"][:, :2] = rng.uniform(-0.8, 0.8, (len(GRID), 2))
    args["scene"] = args["model"] + POSE[:3, 3]
    args["scene_normals"] = args["normals"].copy()
    args["initial_pose"][:3, :3] = Rotation.from_rotvec([0.09, 0.03, -0.02]).as_matrix()
    args["initial_pose"][:3, 3] += [0.7, -0.2, 1.4]
    return args


@pytest.mark.parametrize("mode", MODES)
def test_strength_zero_is_the_same_trajectory_including_three_plus_seventeen(mode):
    args = _tilted(mode)
    args["depth"][:, :90] = 550
    args["depth"][:, 90:] = 648
    args["mask"][:] = False
    expected = _baseline(args)
    for steps in (1, 3, 20):
        actual = refine_occluded(**args, strength=0, iterations=steps)
        np.testing.assert_array_equal(actual, _baseline(args, steps))
    args["initial_pose"] = _baseline(args, 3)
    resumed = refine_occluded(**args, strength=0, iterations=17, start_iteration=3)
    np.testing.assert_array_equal(resumed, expected)


@pytest.mark.parametrize("mode", MODES)
def test_missing_depth_is_neutral_and_inputs_can_be_read_only(mode):
    args = _tilted(mode)
    args["depth"][:] = np.resize([np.nan, np.inf, -np.inf, 0, -1], SHAPE)
    args["mask"][:] = False
    for a in args.values():
        if isinstance(a, np.ndarray):
            a.setflags(write=False)
    with np.errstate(invalid="raise", divide="raise"):
        actual = refine_occluded(**args)
    np.testing.assert_array_equal(actual, _baseline(args))
    assert not np.shares_memory(actual, args["initial_pose"])


@pytest.mark.parametrize("mode", MODES)
def test_closer_return_outside_mask_softly_reduces_false_correspondences(mode):
    args = _inputs(mode=mode)
    # Two strips of occluder leave nearby cloud samples, offset in Z.
    stripe = np.abs(GRID[:, 0]) == 8
    args["scene"][stripe, 2] += 1
    args["scene"][stripe, 0] += 2 * np.sign(GRID[stripe, 0])
    args["depth"][:, [82, 98]] = 560
    args["mask"][:, [82, 98]] = False
    shifts = [
        refine_occluded(**args, strength=s, iterations=1)[2, 3] - 600
        for s in (0, 0.5, 1)
    ]
    assert 0 < shifts[2] < shifts[1] < shifts[0]
    if mode == "zbuf":
        # Weight multiplier at iteration 0 is tau/dz = 8/40.
        assert shifts[2] == pytest.approx(10 * 0.2 / (15 + 10 * 0.2))
    # Within the target mask a nearer observation is not an external occluder.
    args["mask"][:] = True
    np.testing.assert_array_equal(
        refine_occluded(**args, iterations=1), _baseline(args, 1)
    )


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("inside", [True, False])
def test_unmatched_front_layer_free_space_penalty_is_bounded(mode, inside):
    # 50 extra samples violate free space, twice the number of ICP matches.
    # They are too far from the scene cloud to provide ICP correspondences.
    extra = np.vstack((GRID + [48, 0, 0], GRID - [48, 0, 0]))
    args = _inputs(
        model=np.vstack((extra, GRID)),
        normals=np.tile(FRONT, (3, 1)),
        mode=mode,
        mask=np.full(SHAPE, 255 * inside, dtype=np.uint8),
        depth=np.full(SHAPE, 600, dtype=np.uint16),
    )
    args["depth"][:, :60] = 4000
    args["depth"][:, 120:] = 4000
    result = refine_occluded(**args, iterations=1)
    weight = 0.1 if inside else 0.025
    plane = 1.05 if mode == "robust" else 1.0
    assert result[2, 3] - 600 == pytest.approx(5.0 * weight / (plane + weight))
    np.testing.assert_allclose(result[:3, :3], np.eye(3), atol=1e-12)


def test_asymmetric_free_space_update_pushes_the_violating_side_away():
    args = _inputs()
    args["depth"][76, :] = 1000
    result = refine_occluded(**args, iterations=1)
    assert result[2, 3] > 600
    assert result[2, 1] > 0
    assert np.linalg.det(result[:3, :3]) == pytest.approx(1)


@pytest.mark.parametrize("mode", MODES)
def test_schedule_revisits_a_stationary_pose_and_resumes_exactly(mode):
    args = _inputs(mode=mode, depth=np.full(SHAPE, 607.0))
    # The conflict only becomes active at step index 4. Early convergence
    # before the threshold crosses 7 mm must not suppress the depth signal.
    early = _baseline(args, 3)
    np.testing.assert_array_equal(early, refine_occluded(**args, iterations=3))
    result = refine_occluded(**args)
    assert result[2, 3] > 600.1
    resumed = refine_occluded(
        **(args | {"initial_pose": early}), start_iteration=3, iterations=17
    )
    np.testing.assert_array_equal(resumed, result)


@pytest.mark.parametrize("mode", MODES)
def test_active_depth_steps_are_invariant_to_checkpoint_boundaries(mode):
    args = _tilted(mode)
    args["depth"][:, :90] = 535
    args["depth"][:, 90:] = 620
    args["mask"][:, :90] = False
    result = refine_occluded(**args)
    args["initial_pose"] = refine_occluded(**args, iterations=3)
    resumed = refine_occluded(**args, iterations=17, start_iteration=3)
    np.testing.assert_array_equal(resumed, result)
    np.testing.assert_allclose(result[:3, :3].T @ result[:3, :3], np.eye(3), atol=1e-12)


def test_diameter_tolerance_is_clipped_and_tightens_over_twenty_steps():
    for diameter, base in ((10, 3), (100, 4), (500, 6)):
        values = [_tolerance(diameter, i) for i in range(20)]
        assert values[0] == 2 * base
        assert values[-1] == 0.5 * base
        assert np.all(np.diff(values) < 0)
        assert _tolerance(diameter, 25) == values[-1]


def test_backfaces_and_self_occluded_samples_cannot_contribute():
    args = _inputs(
        model=np.vstack((GRID, GRID + [0, 0, 4], GRID - [0, 0, 3])),
        normals=np.vstack((FRONT, FRONT, -FRONT)),
    )
    np.testing.assert_array_equal(refine_occluded(**args), POSE)


@pytest.mark.parametrize(
    "options",
    [
        {"scene": SCENE[:5], "scene_normals": FRONT[:5]},
        {"scene": SCENE + [0, 0, 30]},
        {"scene_normals": FRONT * 0},
        {"normals": -FRONT},
        {"model": GRID + [300, 0, 0]},
        {"model": GRID - [0, 0, 700]},
    ],
)
def test_depth_alone_never_initiates_an_update(options):
    args = _inputs(**options, depth=np.full(SHAPE, 650.0))
    np.testing.assert_array_equal(refine_occluded(**args), POSE)


@pytest.mark.parametrize(
    "options",
    [
        {"mode": "full"},
        {"diameter": np.nan},
        {"diameter": 0},
        {"iterations": 0},
        {"iterations": 0.5},
        {"start_iteration": -1},
        {"start_iteration": 1.5},
        {"strength": -0.1},
        {"strength": 1.1},
        {"strength": np.inf},
        {"depth": np.zeros((1, 3))},
        {"mask": np.zeros((*SHAPE, 3))},
        {"cutoff": 0},
        {"scene_normals": FRONT[:5]},
        {"initial_pose": np.eye(3)},
        {"K": np.eye(4)},
        {"model": GRID * np.nan},
    ],
)
def test_invalid_inputs(options):
    with pytest.raises(ValueError):
        refine_occluded(**_inputs(**options))


@pytest.mark.parametrize("mode", MODES)
def test_depth_ablation_isolates_terms(mode):
    args = _inputs(mode=mode, depth=np.full(SHAPE, 900.0))
    both = refine_occluded(**args, iterations=1)
    assert both[2, 3] > 600
    for name in ("inside", "front"):
        np.testing.assert_array_equal(
            refine_occluded(**args, effect=name, iterations=1), both
        )
    for name in ("rear", "outside"):
        np.testing.assert_array_equal(
            refine_occluded(**args, effect=name, iterations=1), POSE
        )
    with pytest.raises(ValueError):
        refine_occluded(**args, effect="invalid")
