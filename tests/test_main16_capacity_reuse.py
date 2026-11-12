"""Bounded reuse of actual device receipts, not another device acceptance claim."""

import copy
import hashlib
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import time

import pytest

import test_main16_launcher as stage
import main16_capacity_reuse as reuse
from fvtr.io.artifacts import atomic_json
from fvtr.io.storage import Storage


def with_changed_file(source, path, payload=b"previous preparation implementation"):
    source = copy.deepcopy(source)
    for row in source["inventory"]:
        if row["path"] == path:
            row.update(
                sha256=hashlib.sha256(payload).hexdigest(),
                normalized_bytes=len(payload),
            )
            break
    else:
        raise AssertionError(path)
    hasher = hashlib.sha256()
    for row in source["inventory"]:
        name = row["path"].encode()
        hasher.update(len(name).to_bytes(8, "big") + name)
        hasher.update(bytes.fromhex(row["sha256"]))
    source["sha256"] = hasher.hexdigest()
    return source


def write_fixture(root, mutation=None):
    reports = stage.capacity_reports()
    current = stage.helper.source_fingerprint(include_inventory=True)
    old = with_changed_file(current, "src/fvtr/io/scannet_multiframe.py")
    runtime = reuse.runtime_environment()
    for report in reports:
        report["source_tree"] = copy.deepcopy(old)
        report["sp_gate"]["source_tree"] = reuse.identity(old)
        report["memory_runtime"] = dict(runtime, device=f"npu:{report['rank'] % 8}")
    if mutation:
        mutation(reports)
    budget = dict(
        capacity_evidence_sha256=reuse.digest(reports), parent_sha256="a" * 64
    )
    base = root / "launcher/main16"
    atomic_json(base / "budget.json", budget)
    atomic_json(base / "parent.json", dict(sha256="a" * 64))
    for node in range(8):
        atomic_json(
            base / f"capacity/accepted04/node{node}.json",
            dict(node=node, reports=reports[node * 8 : node * 8 + 8]),
        )
    return reports


def test_preparation_only_reuse_keeps_every_rank_gate_and_recomputes_budget(tmp_path):
    root = tmp_path / "prior"
    write_fixture(root)
    reports, nodes, proof = reuse.read_reuse(
        Storage("local"), str(root), "accepted04", "a" * 64
    )
    assert len(nodes) == 8 and len(reports) == 64
    assert [x["path"] for x in proof["allowed_changes"]] == [
        "src/fvtr/io/scannet_multiframe.py"
    ]
    budget = stage.helper.select_budget(reports, "a" * 64, stage.TEMPLATE, reuse=proof)
    assert budget["steps"] > 64
    assert budget["scientific_source"] == stage.helper.source_fingerprint(
        scientific_only=True
    )
    reports[63]["sp_gate"]["checks"][0]["arms"]["common_state"]["passed"] = False
    proof["capacity_evidence_sha256"] = reuse.digest(reports)
    with pytest.raises(ValueError, match="equivalence gate"):
        stage.helper.select_budget(reports, "a" * 64, stage.TEMPLATE, reuse=proof)


@pytest.mark.parametrize(
    "path",
    [
        "src/fvtr/models/hybrid.py",
        "src/fvtr/training/optimizer.py",
        "src/fvtr/training/capacity.py",
        "scripts/check_scene_parallel.py",
        "scripts/sp_gate_policy.py",
        "src/fvtr/io/npu_checkpoint.py",
    ],
)
def test_model_optimizer_probe_gate_and_checkpoint_changes_require_new_device_probe(
    path,
):
    current = stage.helper.source_fingerprint(include_inventory=True)
    old = with_changed_file(current, path)
    with pytest.raises(ValueError, match="new probe"):
        reuse.verify_sources(old, current)


def test_forged_inventory_rejected():
    current = stage.helper.source_fingerprint(include_inventory=True)
    changed = copy.deepcopy(current)
    changed["inventory"][0]["sha256"] = "a" * 64
    with pytest.raises(ValueError, match="inventory SHA256"):
        reuse.verify_sources(changed, current)


def test_incomplete_receipt_hash_and_runtime_differences_rejected(tmp_path):
    root = tmp_path / "prior"
    write_fixture(root)
    storage = Storage("local")
    with pytest.raises(ValueError, match="runtime/allocator"):
        reuse.read_reuse(
            storage,
            str(root),
            "accepted04",
            "a" * 64,
            current_runtime=dict(torch_version="wrong"),
        )
    path = root / "launcher/main16/capacity/accepted04/node7.json"
    original = json.loads(path.read_text())
    mutated = copy.deepcopy(original)
    mutated["reports"][0]["status"] = "failed"
    atomic_json(path, mutated)
    with pytest.raises(ValueError, match="sealed budget SHA256"):
        reuse.read_reuse(storage, str(root), "accepted04", "a" * 64)
    original["reports"].pop()
    atomic_json(path, original)
    with pytest.raises(ValueError, match="node 7 is incomplete"):
        reuse.read_reuse(storage, str(root), "accepted04", "a" * 64)


def test_parent_mismatch_rejected(tmp_path):
    root = tmp_path / "prior"
    write_fixture(root)
    with pytest.raises(ValueError, match="parent checkpoint"):
        reuse.read_reuse(Storage("local"), str(root), "accepted04", "b" * 64)


def test_explicit_target_is_not_cut_to_time_budget_and_cannot_mutate():
    reports = stage.capacity_reports(seconds=50)
    budget = stage.helper.select_budget(
        reports,
        "a" * 64,
        stage.TEMPLATE,
        total_hours=24,
        target_steps=4096,
    )
    assert budget["steps"] == 4096
    assert budget["budget_basis"] == "explicit_target_updates"
    assert budget["total_hours"] is None and not budget["time_budget_enforced"]
    assert budget["forecast_total_seconds"] > 24 * 3600
    stage.helper.validate_requested_budget(budget, budget, 48, 4096)
    with pytest.raises(ValueError, match="sealed explicit"):
        stage.helper.validate_requested_budget(budget, budget, 48, 2048)
    with pytest.raises(ValueError, match="immutable time"):
        stage.helper.validate_requested_budget(budget, budget, 48, None)


@pytest.mark.parametrize("bad_node", [None, 7])
def test_eight_process_reuse_requires_every_nodes_checkout_and_runtime(
    tmp_path, bad_node
):
    prior = tmp_path / "prior"
    write_fixture(prior)
    roots = [str(tmp_path / "owner"), str(tmp_path / "output")]
    for root in roots:
        atomic_json(Path(root) / "launcher/main16/parent.json", dict(sha256="a" * 64))

    def run(node):
        env = dict(os.environ)
        if node == bad_node:
            env["PYTORCH_NPU_ALLOC_CONF"] = "deliberately_different_for_test"
        output = tmp_path / f"node{node}/budget.json"
        output.parent.mkdir(parents=True)
        return subprocess.run(
            [
                sys.executable,
                str(stage.ROOT / "scripts/prepare_main16_stage.py"),
                "reuse-budget",
                "--root",
                roots[0],
                "--root",
                roots[1],
                "--node-rank",
                str(node),
                "--campaign-id",
                "new_run",
                "--attempt-id",
                "fresh_reuse",
                "--reuse-source-root",
                str(prior),
                "--reuse-capacity-attempt",
                "accepted04",
                "--template",
                str(stage.TEMPLATE),
                "--output",
                str(output),
                "--backend",
                "local",
                "--timeout",
                "30",
                "--started",
                str(time.time()),
                "--target-steps",
                "4096",
            ],
            cwd=stage.ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=55,
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(run, range(8)))
    if bad_node is None:
        assert all(r.returncode == 0 for r in results), "\n".join(
            r.stderr for r in results
        )
        budgets = [
            json.loads((Path(r) / "launcher/main16/budget.json").read_text())
            for r in roots
        ]
        assert budgets[0] == budgets[1]
        assert budgets[0]["steps"] == 4096 and "capacity_reuse" in budgets[0]
        assert (
            len(
                list(
                    (Path(roots[0]) / "launcher/main16/capacity/fresh_reuse").glob(
                        "node*.json"
                    )
                )
            )
            == 8
        )
    else:
        assert all(r.returncode != 0 for r in results)
        assert not (Path(roots[0]) / "launcher/main16/budget.json").exists()
