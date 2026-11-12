"""Sealed-window reader checks preserve producer output without beam replay."""

import copy
import random
from itertools import combinations
from unittest.mock import patch

import pytest

from fvtr.data.materialized_windows import validate_materialized_windows
from fvtr.data.scannet_windows import (
    EIGHT_POLICY,
    POLICY,
    POLICY_VIEWS,
    SIXTEEN_POLICY,
    windows_for_policy,
)


def graph(count=26, *, seed=None):
    rng = random.Random(seed)
    frames = [f"frame_{i:04d}" for i in range(count)]
    ordinals = list(range(count))
    if seed is not None:
        # Original ordinals retain excluded-frame gaps rather than reindexing.
        ordinals = [0]
        for _ in frames[1:]:
            ordinals.append(ordinals[-1] + rng.choice((1, 1, 2)))
    indices = dict(zip(frames, ordinals))
    pairs = [
        [a, b]
        for a, b in combinations(frames, 2)
        if indices[b] - indices[a] <= 8 and (seed is None or rng.random() < 0.82)
    ]
    return {
        "id": "fixture",
        "frames": frames,
        "source_indices": indices,
        "training_pairs": pairs,
    }


def sealed(policy=EIGHT_POLICY):
    scene = graph()
    scene["training_windows"] = windows_for_policy(scene, policy)
    assert scene["training_windows"]
    return scene


@pytest.mark.parametrize("policy", POLICY_VIEWS)
@pytest.mark.parametrize("seed", [None, *range(8)])
def test_every_original_producer_window_is_accepted_without_replay(policy, seed):
    scene = graph(seed=seed)
    original = windows_for_policy(scene, policy)
    scene["training_windows"] = original
    before = copy.deepcopy(scene)
    with patch(
        "fvtr.data.scannet_windows.windows_for_policy",
        side_effect=AssertionError("reader must not replay producer"),
    ):
        assert validate_materialized_windows(scene, policy) is original
    assert scene == before


@pytest.mark.parametrize("policy", POLICY_VIEWS)
def test_empty_materialized_output_is_a_caller_coverage_decision(policy):
    scene = graph(3)
    scene["training_windows"] = []
    assert validate_materialized_windows(scene, policy) is scene["training_windows"]


@pytest.mark.parametrize("policy", POLICY_VIEWS)
def test_original_ordinal_entry_consistency(policy):
    scene = sealed(policy)
    scene["frame_entries"] = {
        frame: {"source_index": index}
        for frame, index in scene["source_indices"].items()
    }
    validate_materialized_windows(scene, policy)
    scene["frame_entries"][scene["frames"][0]]["source_index"] = 99
    with pytest.raises(ValueError, match="source ordinal differs"):
        validate_materialized_windows(scene, policy)


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s.pop("training_windows"),
        lambda s: s.update(training_windows=None),
        lambda s: s.update(training_windows=tuple(s["training_windows"])),
        lambda s: s["training_windows"].__setitem__(0, tuple(s["training_windows"][0])),
        lambda s: s["training_windows"][0].pop(),
        lambda s: s["training_windows"][0].__setitem__(1, "forged"),
        lambda s: s["training_windows"][0].__setitem__(1, []),
        lambda s: s["training_windows"][0].__setitem__(1, s["training_windows"][0][0]),
        lambda s: s["training_windows"][0].reverse(),
        lambda s: s["training_windows"].insert(1, s["training_windows"][0].copy()),
        lambda s: s["training_windows"].reverse(),
        lambda s: s["frames"].append(s["frames"][0]),
        lambda s: s["frames"].reverse(),
        lambda s: s["source_indices"].pop(s["frames"][0]),
        lambda s: s["source_indices"].update(forged=200),
        lambda s: s["source_indices"].__setitem__(s["frames"][0], True),
        lambda s: s["source_indices"].__setitem__(s["frames"][0], -1),
        lambda s: s["source_indices"].__setitem__(s["frames"][1], 0),
        lambda s: s["training_pairs"].append(s["training_pairs"][0].copy()),
        lambda s: s["training_pairs"].append([s["frames"][0], s["frames"][-1]]),
        lambda s: s["training_pairs"].append([s["frames"][0], "forged"]),
        lambda s: s["training_pairs"][0].reverse(),
    ],
)
def test_malformed_or_tampered_records_fail(change):
    scene = sealed()
    change(scene)
    with pytest.raises(ValueError, match="Invalid materialized windows"):
        validate_materialized_windows(scene, EIGHT_POLICY)


@pytest.mark.parametrize("policy", POLICY_VIEWS)
def test_missing_initial_clique_edge_fails(policy):
    scene = sealed(policy)
    window = scene["training_windows"][0]
    scene["training_pairs"].remove([window[0], window[2]])
    with pytest.raises(ValueError, match="initial four-view clique"):
        validate_materialized_windows(scene, policy)


@pytest.mark.parametrize("policy", [EIGHT_POLICY, SIXTEEN_POLICY])
@pytest.mark.parametrize("failure", ["previous", "second_support"])
def test_missing_extension_evidence_fails(policy, failure):
    scene = sealed(policy)
    window = scene["training_windows"][0]
    if failure == "previous":
        scene["training_pairs"].remove([window[3], window[4]])
    else:
        scene["training_pairs"] = [
            p
            for p in scene["training_pairs"]
            if not (p[1] == window[4] and p[0] in window[:3])
        ]
    with pytest.raises(ValueError, match="redundant audited connectivity"):
        validate_materialized_windows(scene, policy)


def test_structural_validation_does_not_claim_canonical_provenance():
    scene = sealed(POLICY)
    # This alternative clique is valid but is not the canonical max-spread choice.
    scene["training_windows"] = [scene["frames"][:4]]
    assert scene["training_windows"] != windows_for_policy(scene, POLICY)
    assert validate_materialized_windows(scene, POLICY) == [scene["frames"][:4]]
    # Caller SHA/manifest provenance must reject replacing sealed contents.


def test_distinct_windows_cannot_share_one_reference():
    scene = graph()
    scene["training_windows"] = [
        scene["frames"][:4],
        scene["frames"][:3] + [scene["frames"][4]],
    ]
    with pytest.raises(ValueError, match="repeats or reorders a reference"):
        validate_materialized_windows(scene, POLICY)


def test_large_materialized_input_does_not_call_any_window_generator():
    scene = graph(1200)
    scene["training_windows"] = [
        scene["frames"][i : i + 16] for i in range(len(scene["frames"]) - 15)
    ]
    with patch(
        "fvtr.data.scannet_windows._connected_windows",
        side_effect=AssertionError("no canonical enumeration"),
    ):
        assert (
            validate_materialized_windows(scene, SIXTEEN_POLICY)
            is scene["training_windows"]
        )


def test_unknown_policy_is_rejected():
    with pytest.raises(ValueError, match="Unknown native multiframe policy"):
        validate_materialized_windows(sealed(), "unknown")
