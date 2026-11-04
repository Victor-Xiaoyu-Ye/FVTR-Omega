"""Occlusion must not masquerade as a bad pair or hide free-space violations."""

from copy import deepcopy

import numpy as np
import pytest

from fvtr.io.mvs_experiment import _verify_pair_geometry
from fvtr.io.visibility_geometry import PROTOCOL, measure_pair, validate_result


def render(camera_x, foreground=(-0.5, 1.0)):
    """Raycast a bounded z=2 foreground panel and an infinite z=4 background."""
    h, w = 512, 1024
    _, xs = np.mgrid[:h, :w]
    world_x_at_panel = camera_x + (xs - 512) / 512 * 2
    depth = np.where(
        (world_x_at_panel >= foreground[0]) & (world_x_at_panel <= foreground[1]),
        2.0,
        4.0,
    )
    pose = np.eye(4)
    pose[0, 3] = camera_x
    return {
        "depth": depth,
        "valid": np.ones_like(depth, dtype=bool),
        "intrinsics": np.array([[512.0, 0, 512], [0, 512.0, 256], [0, 0, 1]]),
        "camera_to_world": pose,
    }


def test_real_occlusion_passes_both_directions_but_legacy_fails():
    first, second = render(-1.5), render(1.5)
    with pytest.raises(ValueError, match="correspondence failed"):
        _verify_pair_geometry(first, second, PROTOCOL)
    for a, b in ((first, second), (second, first)):
        row = measure_pair(a, b, PROTOCOL)
        validate_result(row, PROTOCOL)
        assert row["passed"] and row["occluded_points"] > 0
        assert row["median_relative_z_error"] == 0
        assert row["free_space_violation_points"] == 0
        assert row["visible_overlap_fraction"] >= 0.25
    assert measure_pair(first, second, PROTOCOL)["raw_median_relative_z_error"] > 0.1


@pytest.mark.parametrize("corruption", ["depth", "pose"])
def test_wrong_depth_or_camera_still_fails(corruption):
    first, second = render(0), render(0)
    if corruption == "depth":
        first["depth"] *= 0.5
    else:
        first["camera_to_world"][2, 3] = -0.8
    row = measure_pair(first, second, PROTOCOL)
    assert not row["passed"]
    assert "visible_depth_disagreement" in row["failure_reasons"]
    assert "free_space_violation" in row["failure_reasons"]
    assert row["occluded_points"] == 0
    with pytest.raises(ValueError):
        validate_result(row, PROTOCOL)


def test_occlusion_filter_does_not_hide_missing_support_or_front_contradictions():
    first, second = render(0), render(0)
    first["depth"] *= 2
    row = measure_pair(first, second, PROTOCOL)
    assert row["occluded_fraction"] == 1
    assert "insufficient_visible_support" in row["failure_reasons"]
    # Majority hidden; some correct points remain, plus a substantial free-space
    # contradiction. The median alone would accept this pair.
    first["depth"][:, :256] = second["depth"][:, :256]
    first["depth"][:, 256:320] = second["depth"][:, 256:320] * 0.5
    row = measure_pair(first, second, PROTOCOL)
    assert row["median_relative_z_error"] == 0
    assert row["visible_overlap_fraction"] > PROTOCOL["min_overlap_fraction"]
    assert row["free_space_violation_fraction"] > 0.1
    assert row["failure_reasons"] == ["free_space_violation"]


def test_agreement_tolerance_is_symmetric_before_occlusion_filter():
    first, second = render(0), render(0)
    first["depth"] *= 1.07
    for a, b in ((first, second), (second, first)):
        row = measure_pair(a, b, PROTOCOL)
        validate_result(row, PROTOCOL)
        assert row["occluded_points"] == 0
        assert row["free_space_violation_points"] == 0


def test_invalid_holes_are_not_used_as_target_surface_and_no_overlap_is_failure():
    first, second = render(0), render(0)
    second["valid"][:, :512] = False
    second["depth"][:, :512] = np.nan
    row = measure_pair(first, second, PROTOCOL)
    validate_result(row, PROTOCOL)
    assert row["overlap_fraction"] == 0.5
    second["valid"][:] = False
    row = measure_pair(first, second, PROTOCOL)
    assert not row["passed"] and row["overlapping_valid_points"] == 0
    assert "insufficient_projected_overlap" in row["failure_reasons"]
    assert row["median_relative_z_error"] is None


@pytest.mark.parametrize("side", [0, 1])
def test_nonfinite_valid_geometry_remains_fatal(side):
    pair = [render(0), render(0)]
    pair[side]["depth"][0, 0] = np.nan
    with pytest.raises(ValueError, match="Nonfinite/nonpositive"):
        measure_pair(*pair, PROTOCOL)


@pytest.mark.parametrize(
    "key,value",
    [
        ("visible_points", 1),
        ("visible_overlap_fraction", 0.9),
        ("median_relative_z_error", float("nan")),
        ("geometry_version", 1),
        ("passed", False),
        ("failure_reasons", ["hidden"]),
        ("raw_signed_relative_z_quantiles", [1, 0, -1]),
    ],
)
def test_sealed_evidence_rejects_tampering(key, value):
    frame = render(0)
    row = measure_pair(frame, frame, PROTOCOL)
    validate_result(row, PROTOCOL)
    changed = deepcopy(row)
    changed[key] = value
    with pytest.raises(ValueError):
        validate_result(changed, PROTOCOL)
