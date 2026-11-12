"""Reuse device evidence only across enumerated preparation-only changes."""

import hashlib
import json
import os
import re

from fvtr.io.storage import join
from fvtr.training.longrun import source_fingerprint


# These files do not implement the model, training math, capacity probe or SP gate.
# An unlisted difference requires a new device probe, rather than a wildcard bypass.
PREPARATION_ONLY = {
    "scripts/cluster/train_main16_v17.sh",
    "scripts/cluster/train_baseline.sh",
    "scripts/check_main16_launch.py",
    "scripts/run_cpu_job.py",
    "scripts/publish_run.py",
    "scripts/prepare_main16_stage.py",
    "scripts/main16_capacity_reuse.py",
    "scripts/prepare_multiframe_inputs.py",
    "src/fvtr/io/scannet_multiframe.py",
    "src/fvtr/io/dataset_preparation.py",
    "src/fvtr/io/main16_recovery.py",
    "src/fvtr/io/scannet_anchor_reuse.py",
    "src/fvtr/io/scannet_window_cache.py",
    "src/fvtr/io/scannet_prepared_validation.py",
    "src/fvtr/io/scannet_sealed_inputs.py",
    "scripts/cluster/paper_v18_phase.sh",
    "scripts/cluster/train_paper_v18.sh",
    "scripts/paper_plan.py",
    "scripts/paper_history.py",
    "scripts/paper_suite.py",
    "scripts/paper_collection.py",
}
# This reviewed reader change consumes the same SHA-pinned, ordered window list
# instead of rerunning its CPU beam search. It does not run inside capacity/SP
# probes. Permit these exact bytes only, never arbitrary future reader changes.
REVIEWED_READER_TRANSITIONS = {
    "src/fvtr/data/scannetpp.py": (
        "b2a25de6978d9f1ed155e8b4ac5354bf827d3b163b617b14163b0a4ff5889f01",
        "720a8b7ba4ea14c2ffd66004d83edbc1ba75c0cc9b0210fef010a435eb6f6605",
    ),
    "src/fvtr/data/materialized_windows.py": (
        None,
        "0083a7da67046ba904d603cc94c475dd5d3381899563adb3a9f2e97f57827cc3",
    ),
}
REMOVED_UNUSED_AUDIT = {
    "configs/wai_dl3dv_audit.json",
    "scripts/audit_wai_dataset.py",
    "scripts/cluster/audit_wai_dl3dv.sh",
    "scripts/summarize_wai_audit.py",
    "src/fvtr/data/wai_audit.py",
    "src/fvtr/io/wai_audit.py",
    "src/fvtr/io/wai_audit_reports.py",
    "src/fvtr/io/wai_audit_storage.py",
}
ALLOCATOR_KEYS = (
    "PYTORCH_NPU_ALLOC_CONF",
    "PYTORCH_CUDA_ALLOC_CONF",
    "PYTORCH_ALLOC_CONF",
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def identity(value):
    return {k: value.get(k) for k in ("sha256", "files", "version")}


def inventory(source):
    rows, result, hasher = source.get("inventory", []), {}, hashlib.sha256()
    if source.get("version") != 1 or len(rows) != source.get("files"):
        raise ValueError("Capacity source inventory is incomplete")
    for row in rows:
        name, sha = row.get("path", ""), row.get("sha256", "")
        if (
            not name
            or name.startswith("/")
            or "\\" in name
            or ".." in name.split("/")
            or name in result
            or not re.fullmatch(r"[a-f0-9]{64}", sha)
            or type(row.get("normalized_bytes")) is not int
            or row["normalized_bytes"] < 0
        ):
            raise ValueError("Malformed capacity source inventory")
        encoded = name.encode()
        hasher.update(len(encoded).to_bytes(8, "big") + encoded)
        hasher.update(bytes.fromhex(sha))
        result[name] = sha
    if hasher.hexdigest() != source.get("sha256"):
        raise ValueError("Capacity source inventory SHA256 differs")
    return result


def verify_sources(old_source, current_source):
    before, after = inventory(old_source), inventory(current_source)
    changes = []
    for path in sorted(before.keys() | after.keys()):
        if before.get(path) == after.get(path):
            continue
        allowed = (
            path in PREPARATION_ONLY
            or (path in REMOVED_UNUSED_AUDIT and path in before and path not in after)
            or (
                path in REVIEWED_READER_TRANSITIONS
                and (before.get(path), after.get(path))
                == REVIEWED_READER_TRANSITIONS[path]
            )
        )
        if not allowed:
            raise ValueError(
                f"Capacity reuse requires a new probe for source change: {path}"
            )
        changes.append(
            dict(
                path=path,
                previous=before.get(path),
                current=after.get(path),
                scope="reviewed_pinned_window_reader"
                if path in REVIEWED_READER_TRANSITIONS
                else "preparation_only",
            )
        )
    return dict(
        schema="fvtr-main16-capacity-source-reuse-v1",
        original=identity(old_source),
        current=identity(current_source),
        allowed_changes=changes,
    )


def runtime_environment():
    import torch

    # Match runtime_memory_policy, which wrote the original capacity receipt.
    # Distribution metadata may omit the runtime's local build suffix.
    return dict(
        torch_version=str(torch.__version__),
        allocator_environment={key: os.environ.get(key) for key in ALLOCATOR_KEYS},
    )


class CapacityRuntimeMismatch(ValueError):
    def __init__(self, recorded, current, rank, differences):
        self.details = dict(
            schema="fvtr-capacity-runtime-mismatch-v1",
            recorded_rank=rank,
            recorded=recorded,
            current=current,
            differences=differences,
        )
        super().__init__(
            "Reused capacity runtime/allocator differs: "
            + json.dumps(self.details, sort_keys=True)
        )


def validate_runtime(report, current):
    runtime = report.get("memory_runtime", {})
    recorded = {
        key: runtime.get(key) for key in ("torch_version", "allocator_environment")
    }
    differences = {}
    device = runtime.get("device")
    if not str(device).startswith("npu:"):
        differences["recorded_device"] = dict(expected="npu:<index>", actual=device)
    before, after = recorded["torch_version"], current.get("torch_version")
    if not isinstance(before, str) or not before or before != after:
        differences["torch_version"] = dict(recorded=before, current=after)
    old_env, new_env = (
        recorded["allocator_environment"],
        current.get("allocator_environment"),
    )
    if (
        not isinstance(old_env, dict)
        or not isinstance(new_env, dict)
        or (set(old_env) != set(ALLOCATOR_KEYS) or set(new_env) != set(ALLOCATOR_KEYS))
    ):
        differences["allocator_environment"] = dict(recorded=old_env, current=new_env)
    else:
        for key in ALLOCATOR_KEYS:
            if old_env[key] != new_env[key] or any(
                value is not None and not isinstance(value, str)
                for value in (old_env[key], new_env[key])
            ):
                differences[f"allocator_environment.{key}"] = dict(
                    recorded=old_env[key], current=new_env[key]
                )
    if differences:
        raise CapacityRuntimeMismatch(
            recorded, current, report.get("rank"), differences
        )


def read_reuse(storage, root, attempt, parent_sha, current_runtime=None):
    """Read the sealed 64-rank receipt set and prove unchanged consumed code."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", attempt):
        raise ValueError("Invalid reused capacity attempt")
    base = join(root, "launcher/main16")
    budget = json.loads(storage.read_control(join(base, "budget.json")))
    parent = json.loads(storage.read_control(join(base, "parent.json")))
    if parent.get("sha256") != parent_sha or budget.get("parent_sha256") != parent_sha:
        raise ValueError("Reused capacity parent checkpoint differs")
    reports, node_receipts = [], []
    for node in range(8):
        row = json.loads(
            storage.read_control(join(base, f"capacity/{attempt}/node{node}.json"))
        )
        if row.get("node") != node or sorted(
            r.get("rank", -1) for r in row.get("reports", [])
        ) != list(range(node * 8, node * 8 + 8)):
            raise ValueError(f"Reused capacity node {node} is incomplete")
        node_receipts.append(row)
        reports.extend(row["reports"])
    if digest(reports) != budget.get("capacity_evidence_sha256"):
        raise ValueError(
            "Reused capacity receipt set differs from sealed budget SHA256"
        )
    old_source = reports[0]["source_tree"]
    current = source_fingerprint(include_inventory=True)
    proof = verify_sources(old_source, current)
    if current_runtime is None:
        current_runtime = runtime_environment()
    for report in reports:
        if identity(report["source_tree"]) != identity(old_source):
            raise ValueError("Reused capacity ranks have different source trees")
        # Validate inventories too; a matching header cannot conceal different entries.
        if inventory(report["source_tree"]) != inventory(old_source):
            raise ValueError("Reused capacity source inventories disagree")
        validate_runtime(report, current_runtime)
    proof.update(
        source_root=root,
        source_attempt=attempt,
        original_budget_sha256=digest(budget),
        capacity_evidence_sha256=digest(reports),
        original_scientific_source=reports[0]["identity"]["scientific_source"],
        current_scientific_source=source_fingerprint(scientific_only=True),
        runtime=current_runtime,
        evidence_limit="Prior NPU capacity/SP evidence reused; not a new device run or measured OBS throughput",
    )
    return reports, node_receipts, proof
