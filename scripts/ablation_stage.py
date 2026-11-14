"""Validate new-arm device evidence and render its independent measurement."""

import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import atomic_json, sha256
from fvtr.paper_eval.study import BASE_HASHES
from fvtr.training.longrun import source_fingerprint, validate_longrun
from sp_gate_policy import (
    ADAM_POLICY, ANGLE_POLICY, ATOL, COMPARISON_POLICY, GATE_SCHEMA,
    GRADIENT_POLICY, RTOL, complete_comparison_receipt,
)


def read_config(path):
    text = os.path.expandvars(Path(path).read_text(encoding="utf-8"))
    if "${" in text:
        raise ValueError("Unresolved ablation configuration variable")
    return yaml.safe_load(text)


def verify_preflight(cfg, gate, capacity, node, *, source=None):
    """Eight local reports plus the next node-agreement barrier cover all64 ranks.

    Model policy, checkpoint, optimizer, scientific source and numerical policies
    are checked explicitly. A full-model/other-arm/old-source receipt cannot pass.
    """
    if type(node) is not int or not 0 <= node < 8:
        raise ValueError("Ablation preflight requires node rank 0..7")
    source = source or source_fingerprint()
    policy = {k: v for k, v in cfg["model"].items() if not k.endswith("_checkpoint")}
    mode = policy.get("module_ablation", {}).get("mode")
    if mode not in ("no_scene_context", "no_query_context", "no_spatial_recovery"):
        raise ValueError("Device receipts must identify a retrained ablation arm")
    if policy["module_ablation"].get("version") != 1:
        raise ValueError("Unsupported ablation policy version")
    safety = validate_longrun(cfg["longrun"])
    expected = dict(
        model=policy, train=cfg["train"], resolution=cfg["data"]["resolution"],
        content_resolution=cfg["data"].get("content_resolution"),
        views=cfg["data"]["views"], world=64,
        memory_limit=safety["max_device_memory_fraction"],
        initialization_sha256=cfg["initialization"]["expected_source_sha256"],
        scientific_source=safety["scientific_source"],
        base_hashes=BASE_HASHES,
    )
    rows = []
    for rank in range(node * 8, (node + 1) * 8):
        gate_path = Path(gate) / f"rank_{rank:05d}.json"
        cap_path = Path(capacity) / f"rank{rank}" / "result.json"
        sp = json.loads(gate_path.read_text(encoding="utf-8"))
        cap = json.loads(cap_path.read_text(encoding="utf-8"))
        checks = sp.get("checks", [])
        strict = sp.get("precision_policy", {}).get("after", {})
        if (
            sp.get("schema") != GATE_SCHEMA or sp.get("passed") is not True
            or sp.get("rank") != rank or sp.get("world_size") != 64
            or sp.get("device") != "npu" or sp.get("source_tree") != source
            or sp.get("model_policy") != policy
            or sp.get("source_sha256") != expected["initialization_sha256"]
            or sp.get("tolerances") != dict(rtol=RTOL, atol=ATOL)
            or sp.get("gradient_policy") != GRADIENT_POLICY
            or sp.get("adam_policy") != ADAM_POLICY
            or sp.get("comparison_policy") != COMPARISON_POLICY
            or sp.get("angle_policy") != ANGLE_POLICY
            or strict.get("conv_allow_hf32") is not False
            or strict.get("matmul_allow_hf32") is not False
            or strict.get("matmul_precision") != "highest"
            or strict.get("precision_mode") != "must_keep_origin_dtype"
            or len(checks) != 3 or not complete_comparison_receipt(checks[0])
            or any(c.get("passed") is not True for c in checks)
            or [c.get("name") for c in checks[1:]] != ["fixture_sp4", "fixture_sp8"]
        ):
            raise ValueError(f"Incomplete or mismatched ablation SP gate: rank={rank}")
        roundtrip = cap.get("checkpoint_roundtrip", {})
        timings = cap.get("full_update_timings", [])
        evaluations = cap.get("evaluation_timings", [])
        positive = lambda x: type(x) in (float, int) and math.isfinite(x) and x > 0
        if (
            cap.get("status") != "passed" or cap.get("rank") != rank
            or cap.get("evidence") != "synthetic_shape_capacity_only"
            or type(cap.get("updates")) is not int or cap["updates"] < 3
            or cap.get("identity") != expected
            or cap.get("base_hashes") != BASE_HASHES
            or any(cap.get("source_tree", {}).get(k) != v for k, v in source.items())
            or cap.get("no_state_reused") is not True or cap.get("no_quality_claim") is not True
            or roundtrip.get("status") != "passed" or roundtrip.get("disposable") is not True
            or roundtrip.get("verified") != ["model", "optimizer", "scheduler", "rng"]
            or not positive(roundtrip.get("seconds"))
            or len(timings) != cap.get("updates")
            or [t.get("step") for t in timings] != list(range(1, cap["updates"] + 1))
            or not timings or timings[0].get("first_adam_update") is not True
            or any(not positive(t.get("seconds")) or t.get("accumulation_steps") != cfg["train"].get("accumulation_steps", 1) for t in timings)
            or {t.get("phase") for t in evaluations} != {"initial_evaluation", "resident_optimizer_evaluation"}
            or any(not positive(t.get("seconds")) for t in evaluations)
        ):
            raise ValueError(f"Incomplete or mismatched ablation capacity: rank={rank}")
        rows.append(dict(rank=rank, sp_sha256=sha256(gate_path), capacity_sha256=sha256(cap_path)))
    return dict(
        schema="fvtr-ablation-preflight-v1", status="passed", mode=mode,
        node_rank=node, world=64, identity=expected, source_tree=source,
        reports=rows, no_training_state_reused=True,
    )


def measurement_config(cfg, run_dir, roots):
    """Keep native16 and all fixed extra protocols; only relocate run artifacts."""
    if len(roots) != 2 or len(set(roots)) != 2:
        raise ValueError("Measurement requires two independent output roots")
    result = copy.deepcopy(cfg)
    result["runtime"].update(output_dir=str(run_dir), destinations=list(roots), resume=False)
    result["runtime"].pop("resume_roots", None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser("verify")
    verify.add_argument("--sp-gate", required=True)
    verify.add_argument("--capacity", required=True)
    verify.add_argument("--node-rank", type=int, required=True)
    measurement = sub.add_parser("measurement-config")
    measurement.add_argument("--run-dir", required=True)
    measurement.add_argument("--root", action="append", required=True)
    for command in (verify, measurement):
        command.add_argument("--config", required=True)
        command.add_argument("--output", required=True)
    args = parser.parse_args()
    cfg = read_config(args.config)
    if args.command == "verify":
        result = verify_preflight(cfg, args.sp_gate, args.capacity, args.node_rank)
        atomic_json(args.output, result)
        print(f"Ablation preflight accepted eight current-policy ranks on node {args.node_rank}", flush=True)
    else:
        result = measurement_config(cfg, args.run_dir, args.root)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(yaml.safe_dump(result, sort_keys=False), encoding="utf-8")


if __name__ == "__main__":
    main()
