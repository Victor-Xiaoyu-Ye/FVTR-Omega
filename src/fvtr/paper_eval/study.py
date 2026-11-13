"""Immutable final-checkpoint evaluation matrix; independent of training suites."""

import copy
import hashlib
import json

from fvtr.experiments.paper_v18 import INPUTS

SCHEMA = "fovea3r-paper-matrix-v1"
SOURCE_RUN = "scannetpp_main16_v17_main16_20261112_startup_04"
CHECKPOINT_SHA = "289986c8b53a1bd8e58d5cccece3dc4a2a0b09923d7a35d7ca8793501e012fb8"
CONTRACT_SHA = "8e9798b07c785f36af32e01edfc49646ecfb58ba63a18e8152cd12e5a896f72d"
BASE_HASHES = {
    "encoder_sha256": "a4489ff49614645db442b42532110594beae7a944d72d34e0f766f60e41c3b09",
    "omega_sha256": "e900833330eb0e570e10543e6108d0dd704fa7c8dbc32738a645987875298896",
}
MODELS = ("ours", "omega", "da3")
RESOLUTIONS = ((584, 876), (876, 1314), (1168, 1752))  # H,W
VIEWS = (1, 2, 4, 8, 16)
MODEL_POLICY = {
    "name": "fastvithd_omega",
    "scene_parallel_size": 8,
    "high_res_memory": {
        "version": 2,
        "tokens_per_frame": 64,
        "channels": 128,
        "heads": 4,
    },
    "scene_tokens": {"version": 2, "tokens": 8, "channels": 128, "heads": 4},
    "activation_checkpointing": True,
    "depth_upsampler": {"type": "pixelshuffle", "scale": 4},
    "freeze_encoder": False,
    "freeze_backend": False,
    "joint_finetune": {"encoder_norm": "frozen_stats"},
    "depth_skip": {
        "version": 2,
        "stages": ["s2", "s3"],
        "channels": 256,
        "placement": "late",
    },
    "detail_recovery": {"version": 1, "channels": 128},
}


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def input_spec(views):
    if views not in VIEWS:
        raise ValueError("Unsupported fixed-window count")
    if views == 16:
        spec = {
            "experiment": "scannetpp_main16_v17_recovery_v1",
            "bundle": None,
            "files": {
                "manifests/scannetpp.json": "b3459c06ac1f714214bdd50a1eef059c84683b11e75e48c14c3bc968563d58e1",
                "manifests/scannetpp_eval_16v.json": "d4665b37596bc23aeac3ccd9bae336ab5b225ab37e6cad83bd90842317a9658b",
            },
        }
    else:
        spec = copy.deepcopy(INPUTS["eight" if views == 8 else "four"])
        spec["files"] = {
            k: v
            for k, v in spec["files"].items()
            if k.endswith(("/scannetpp.json", f"_{views}v.json"))
        }
    spec["window_policy"] = (
        "covisible16_connected_v1"
        if views == 16
        else "covisible8_connected_v1"
        if views == 8
        else "covisible4_v1"
    )
    return spec


def matrix(nodes=8):
    """All three models for a case share one node; no cross-hardware speedups.

    Largest cases start first. Eight local replicas shard the 48 fixed windows;
    there is no 64-rank collective or remote data re-audit in this suite.
    """
    if type(nodes) is not int or not 1 <= nodes <= 15:
        raise ValueError("Matrix nodes must be between 1 and 15")
    cases = [{"content_hw": list(hw), "views": v} for hw in RESOLUTIONS for v in VIEWS]
    cases.sort(
        key=lambda c: c["content_hw"][0] * c["content_hw"][1] * c["views"] ** 1.5,
        reverse=True,
    )
    loads = [0.0] * nodes
    for case in cases:
        node = min(range(nodes), key=lambda n: (loads[n], n))
        h, w = case["content_hw"]
        case.update(id=f"r{w}x{h}_{case['views']}v", node=node, models=list(MODELS))
        loads[node] += h * w * case["views"] ** 1.5
    return {
        "schema": SCHEMA,
        "nodes": nodes,
        "processes_per_node": 8,
        "cases": cases,
        "source_run": SOURCE_RUN,
        "checkpoint_sha256": CHECKPOINT_SHA,
        "windows_per_case": 48,
        "native_hw": [1168, 1752],
        "resolution_policy": "same content; per-model explicit padding; no crop or hidden resize",
        "accuracy_protocol": "one scene depth scale and first-camera gauge; visible-surface cloud, not full mesh",
        "extra_sp8_case": cases[0]["id"],
        "extra_sp8_node": cases[0]["node"],
    }
