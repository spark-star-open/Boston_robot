import numpy as np

from ppf_icp.geometry import as_homogeneous, rotation_about_axis
from ppf_icp.metrics import mssd_mm, symmetry_transforms


def test_no_symmetry_identity_is_zero_and_translation_is_exact():
    pts = np.array([[0.0, 0, 0], [10.0, 0, 0], [0.0, 5, 2]])
    syms = symmetry_transforms({}, 0.05)
    assert len(syms) == 1
    T = np.eye(4)
    assert mssd_mm(T, T, pts, syms) == 0.0
    T2 = as_homogeneous(np.eye(3), np.array([3.0, 4.0, 0.0]))
    assert abs(mssd_mm(T2, T, pts, syms) - 5.0) < 1e-12


def test_discrete_symmetry_is_invariant():
    # A pair of point masses related by 180 degrees around z.
    pts = np.array([[10.0, 0, 0], [-10.0, 0, 0], [0.0, 3, 0]])
    mat = np.diag([-1.0, -1.0, 1.0, 1.0]).reshape(4, 4)
    info = {"symmetries_discrete": [mat.reshape(-1).tolist()]}
    syms = symmetry_transforms(info, 0.05)
    assert len(syms) == 2
    Rz = rotation_about_axis(np.array([0.0, 0.0, 1.0]), np.pi)
    assert mssd_mm(as_homogeneous(Rz, np.zeros(3)), np.eye(4), pts, syms) < 1e-8


def test_continuous_symmetry_rotations_are_nearly_equivalent():
    pts = np.array([[10.0, 0, 5], [-10.0, 0, -2], [0.0, 10.0, 3]])
    info = {"symmetries_continuous": [{"axis": [0, 0, 1], "offset": [0, 0, 0]}]}
    syms = symmetry_transforms(info, 0.02)
    assert len(syms) == int(np.ceil(np.pi / 0.02))
    Rz = rotation_about_axis(np.array([0.0, 0.0, 1.0]), 2 * np.pi / len(syms))
    # Adjacent samples should be nearly equivalent; the residual is only the
    # chosen discretization step times radius (<= 0.02 * diameter by design).
    err = mssd_mm(as_homogeneous(Rz, np.zeros(3)), np.eye(4), pts, syms)
    assert err < 0.81
