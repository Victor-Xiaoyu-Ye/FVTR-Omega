"""Durable parent/budget decisions for the native16, full64-rank campaign.

Only orchestration metadata is written here. Model/optimizer/RNG loading, gates,
publication and reports deliberately reuse the existing training framework.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import atomic_json
from fvtr.io.storage import Storage, join
from fvtr.training.campaign import read_gate, exchange_gate, PromotionRejected
from fvtr.training.completion import read_complete
from fvtr.training.longrun import source_fingerprint
from quality_stage import pin_parent, review, reviewed_parent
from main16_capacity_reuse import CapacityRuntimeMismatch, read_reuse
from sp_gate_policy import (
    ADAM_POLICY,
    ANGLE_POLICY,
    COMPARISON_POLICY,
    ATOL,
    RTOL,
    GATE_SCHEMA,
    GRADIENT_POLICY,
    complete_comparison_receipt,
)

FOUR_RUN = "scannetpp_quality_v16_joint4_quality_20261106_01"
EIGHT_RUN = "scannetpp_quality_v16_joint8_quality_20261106_01"
FOUR_SHA = "d3dfac9fad9283f043ec8b5126a742413b4573d95a153aeb9268219c5bf885df"
META = "launcher/main16"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def optional_json(storage, path):
    try:
        return json.loads(storage.read_control(path))
    except Exception:
        # A transport/permission failure is not an absent object.
        if storage.object_size(path) is not None:
            raise
        return None


def frozen(storage, roots, name, value=None, local=None):
    """Read/repair an immutable decision, never overwrite a conflicting copy."""
    previous = [optional_json(storage, join(r, META, name)) for r in roots]
    present = [p for p in previous if p is not None]
    if present and any(p != present[0] for p in present):
        raise ValueError(f"Conflicting main16 decision: {name}")
    if value is None:
        if not present:
            raise FileNotFoundError(f"No sealed main16 decision: {name}")
        value = present[0]
    elif present and value != present[0]:
        raise ValueError(f"Immutable main16 decision changed: {name}")
    if local is not None:
        atomic_json(local, value)
        errors = []
        for root, old in zip(roots, previous):
            try:
                if old is None:
                    storage.copy(str(local), join(root, META, name))
                if json.loads(storage.read_control(join(root, META, name))) != value:
                    raise IOError("Decision publication readback differs")
            except Exception as exc:
                errors.append(f"{root}: {exc}")
        if errors:
            raise IOError(f"Decision dual publication failed: {errors}")
    return value


def original_roots(storage, owner):
    """Recover the actual original output pair, not a new allocation's empty URL."""
    run = json.loads(storage.read_control(join(owner, "run.json")))
    roots = run["config"]["runtime"]["destinations"]

    def normalized(value):
        return value.replace("\\", "/").rstrip("/")

    if (
        not isinstance(roots, list)
        or len(roots) != 2
        or len({normalized(r) for r in roots}) != 2
        or normalized(owner) not in [normalized(r) for r in roots]
        or any(
            normalized(r).split("/")[-1] != normalized(owner).split("/")[-1]
            for r in roots
        )
    ):
        raise ValueError("Recorded original run destinations differ")
    return roots, run


def select_parent(storage, owner_base):
    """One query, no wait for8. A pilot final64 is never an eligible parent."""
    eight = join(owner_base, EIGHT_RUN)
    try:
        pointer = pin_parent(storage, [eight], expected_step=2000)
        roots, run = original_roots(storage, eight)
        if run["contract"].get("views") != 8:
            raise ValueError("Joint8 parent is not an eight-view contract")
        completed = read_complete(storage, roots, 24, 3)
        if completed["checkpoint"] != pointer:
            raise ValueError("Joint8 fullworker completion differs from final2000")
        for root in roots:
            reviewed_parent(storage, [root], 2000)
        return dict(
            schema="fvtr-main16-parent-v1",
            run=EIGHT_RUN,
            roots=roots,
            sha256=pointer["sha256"],
            step=2000,
            pointer=pointer,
            selection="accepted_joint8_final2000",
            fullworker_gate=completed,
            initialization="weights_only_new_optimizer_scheduler_rng_stream",
        )
    except Exception as exc:
        rejection = f"{type(exc).__name__}: {exc}"
        print(
            f"Joint8 not accepted; immediate pinned joint4 fallback: {rejection}",
            flush=True,
        )
    four = join(owner_base, FOUR_RUN)
    pointer = pin_parent(storage, [four], FOUR_SHA, 1800)
    run = json.loads(storage.read_control(join(four, "run.json")))
    contract = run["contract"]
    if (
        contract.get("views") != 4
        or contract["train"].get("steps") != 1800
        or run.get("contract_sha256") != pointer["contract_sha256"]
        or digest(contract) != pointer["contract_sha256"]
    ):
        raise ValueError("Pinned joint4 run identity differs")
    marker = optional_json(storage, join(four, "review/complete.json"))
    if marker is not None and (
        marker.get("status") != "complete"
        or marker.get("step") != 1800
        or marker.get("checkpoint_sha256") != FOUR_SHA
    ):
        raise ValueError("Pinned joint4 review contradicts final1800")
    return dict(
        schema="fvtr-main16-parent-v1",
        run=FOUR_RUN,
        roots=[four],
        sha256=FOUR_SHA,
        step=1800,
        pointer=pointer,
        selection="user_pinned_joint4_final1800_fallback",
        joint8_rejection=rejection,
        review=marker,
        fullworker_gate=None,
        evidence_limit="Joint4 is the explicitly pinned fallback, not a reverified old24-rank completion or exact resume; full payload SHA and strict tensors are checked by initialization.",
        initialization="weights_only_new_optimizer_scheduler_rng_stream",
    )


def positive(value):
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value > 0
    )


def select_budget(
    reports,
    parent_sha,
    template,
    total_hours=48,
    elapsed_seconds=0,
    *,
    reuse=None,
    target_steps=None,
):
    """Bound total forecast using actual full updates, never an old fixed2000.

    Six hours remain for input preparation, six for review/measurement/recovery.
    Each evaluation/save event is charged at least30min; measured synthetic eval
    and local save/load can increase that allowance, never reduce it. OBS costs
    are not measured by this probe. The forecast is not a wall-clock guarantee.
    """
    if not positive(total_hours) or total_hours > 48 or elapsed_seconds < 0:
        raise ValueError("Budget must be positive and bounded by48 hours")
    if target_steps is not None and (
        type(target_steps) is not int
        or not 128 <= target_steps <= 4096
        or target_steps % 64
    ):
        raise ValueError("Explicit target must be a multiple of64 in128..4096")
    if len(reports) != 64 or sorted(r.get("rank", -1) for r in reports) != list(
        range(64)
    ):
        raise ValueError("Budget requires exactly all64 capacity ranks")
    identity = reports[0]["identity"]
    science = identity.get("scientific_source")
    cfg = yaml.safe_load(Path(template).read_text(encoding="utf-8"))
    model_policy = {
        k: v for k, v in cfg["model"].items() if not k.endswith("_checkpoint")
    }
    sp = model_policy["scene_parallel_size"]
    if type(sp) is not int or sp not in (1, 2, 4, 8):
        raise ValueError("Unsupported fixed scene-parallel topology")
    if (
        identity.get("world") != 64
        or identity.get("views") != 16
        or identity.get("resolution") != [1216, 1792]
        or identity.get("content_resolution") != [1168, 1752]
        or identity.get("model") != model_policy
        or identity.get("initialization_sha256") != parent_sha
        or identity.get("train") != cfg["train"]
        or science
        != (
            reuse["original_scientific_source"]
            if reuse
            else source_fingerprint(scientific_only=True)
        )
    ):
        raise ValueError("Capacity identity differs from native16/fixedSP/new stage")
    update_seconds, evaluation_seconds, checkpoint_seconds = [], [], []
    current_source = reuse["original"] if reuse else source_fingerprint()
    if reuse and (
        reuse["current"] != source_fingerprint()
        or reuse["current_scientific_source"]
        != source_fingerprint(scientific_only=True)
        or reuse["capacity_evidence_sha256"] != digest(reports)
    ):
        raise ValueError("Capacity reuse validation no longer matches this process")

    def source_identity(source):
        return {key: (source or {}).get(key) for key in ("sha256", "files", "version")}

    for report in reports:
        gate = report.get("sp_gate", {})
        checks = gate.get("checks", [])
        trusted = next((c for c in checks if c.get("name") == "trusted4_sp1_sp2"), {})
        if (
            gate.get("schema") != GATE_SCHEMA
            or gate.get("passed") is not True
            or gate.get("rank") != report["rank"]
            or gate.get("world_size") != 64
            or gate.get("device") != "npu"
            or gate.get("model_policy") != model_policy
            or gate.get("source_sha256") != parent_sha
            or source_identity(gate.get("source_tree"))
            != source_identity(report.get("source_tree"))
            or source_identity(report.get("source_tree")) != current_source
            or gate.get("tolerances") != {"rtol": RTOL, "atol": ATOL}
            or gate.get("gradient_policy") != GRADIENT_POLICY
            or gate.get("adam_policy") != ADAM_POLICY
            or gate.get("comparison_policy") != COMPARISON_POLICY
            or gate.get("angle_policy") != ANGLE_POLICY
            or not complete_comparison_receipt(trusted)
            or len(checks) != 3
            or {c.get("name") for c in checks}
            != {"trusted4_sp1_sp2", "fixture_sp4", "fixture_sp8"}
            or not all(c.get("passed") is True for c in checks)
        ):
            raise ValueError(
                "Missing or mismatched allrank scene-parallel equivalence gate"
            )
        timings = report.get("full_update_timings", [])
        checkpoint = report.get("checkpoint_roundtrip", {})
        evaluations = report.get("evaluation_timings", [])
        if (
            report.get("status") != "passed"
            or report.get("identity") != identity
            or report.get("updates", 0) < 3
            or len(timings) < 3
            or [t.get("step") for t in timings] != list(range(1, len(timings) + 1))
            or len(timings) != report["updates"]
            or not timings[0].get("first_adam_update")
            or not all(positive(t.get("seconds")) for t in timings)
            or any(
                t.get("accumulation_steps") != cfg["train"].get("accumulation_steps", 1)
                for t in timings
            )
            or checkpoint.get("status") != "passed"
            or not checkpoint.get("disposable")
            or set(checkpoint.get("verified", []))
            != {"model", "optimizer", "scheduler", "rng"}
            or not positive(checkpoint.get("seconds"))
            or {t.get("phase") for t in evaluations}
            != {"initial_evaluation", "resident_optimizer_evaluation"}
            or not all(positive(t.get("seconds")) for t in evaluations)
        ):
            raise ValueError(
                "Incomplete full-update/evaluation/checkpoint capacity evidence"
            )
        # Compilation/first Adam is already included in elapsed_seconds. Charge
        # subsequent updates from measured resident-state steps, not that one-off.
        update_seconds.extend(t["seconds"] for t in timings[1:])
        evaluation_seconds.extend(t["seconds"] for t in evaluations)
        checkpoint_seconds.append(checkpoint["seconds"])
    per_update = 1.5 * max(update_seconds)
    # Validation runs48 windows per protocol over64 ranks; allow3x synthetic
    # validation plus dual checkpoint I/O margin. Keep the30min floor for OBS.
    per_event = max(1800.0, 3 * max(evaluation_seconds) + 4 * max(checkpoint_seconds))
    reserved = 12 * 3600

    def forecast(steps):
        # Step0, pilot64, final, periodic250 (double counting is conservative).
        return (
            elapsed_seconds
            + reserved
            + steps * per_update
            + (3 + steps // 250) * per_event
        )

    if target_steps is None:
        feasible = [
            n for n in range(128, 4097, 64) if forecast(n) <= total_hours * 3600
        ]
        if not feasible:
            raise ValueError(
                "Measured full updates leave insufficient time for pilot+bounded training+review; no training started"
            )
        steps = max(feasible)
    else:
        steps = target_steps
    scene_batch = (
        (64 // sp)
        * cfg["train"]["scenes_per_rank"]
        * cfg["train"]["accumulation_steps"]
    )
    return dict(
        schema="fvtr-main16-budget-v1",
        steps=steps,
        world=64,
        nodes=8,
        sp=sp,
        data_parallel_replicas=64 // sp,
        effective_scenes_per_update=scene_batch,
        images_per_update=scene_batch * 16,
        total_training_images=scene_batch * 16 * steps,
        patch_tokens_per_frame=532,
        omega_prefix_tokens_per_frame=17,
        independent_scene_tokens=cfg["model"]["scene_tokens"]["tokens"],
        high_res_memory_tokens_per_frame=cfg["model"]["high_res_memory"][
            "tokens_per_frame"
        ],
        train_policy=dict(cfg["train"], steps=steps),
        learning_rate_policy="Preserve inherited joint-stack LRs without64/24 or32/24 scaling; new context groups explicitly configured. New32-scene effective batch is not a matched old24-scene continuation.",
        total_hours=total_hours if target_steps is None else None,
        budget_basis="explicit_target_updates"
        if target_steps is not None
        else "measured_time_budget",
        time_budget_enforced=target_steps is None,
        forecast_reference_hours=total_hours,
        max_updates=4096,
        pilot_updates=64,
        parent_sha256=parent_sha,
        template_sha256=digest(cfg),
        scientific_source=source_fingerprint(scientific_only=True),
        source_inventory=source_fingerprint(
            scientific_only=True, include_inventory=True
        ),
        full_update_seconds_max=max(update_seconds),
        update_safety_factor=1.5,
        charged_seconds_per_update=per_update,
        charged_seconds_per_eval_save=per_event,
        preparation_reserve_seconds=6 * 3600,
        review_measure_reserve_seconds=6 * 3600,
        elapsed_before_budget_seconds=elapsed_seconds,
        forecast_total_seconds=forecast(steps),
        capacity_evidence_sha256=digest(reports),
        evidence="all64 complete-update validation including first Adam; steady steps2+ budget with1.5x reserve; real OBS throughput is unmeasured",
        immutable_before_step0=True,
    )


def wait_for(read, timeout):
    deadline = time.monotonic() + timeout
    while True:
        value = read()
        if value is not None:
            return value
        if time.monotonic() >= deadline:
            raise TimeoutError("Main16 shared handoff did not complete")
        time.sleep(5)


def coordinate(args, storage, name, compute):
    """Node0 seals shared semantic identity; failures are visible to waiting nodes."""
    failed = f"failed-{args.attempt_id}-{name}"
    local = Path(args.output)
    if args.node_rank == 0:
        try:
            value = compute()
            return frozen(storage, args.root, name, value, local)
        except Exception as exc:
            atomic_json(local.with_suffix(".failed.json"), dict(error=str(exc)))
            for root in args.root:
                try:
                    storage.copy(
                        str(local.with_suffix(".failed.json")), join(root, META, failed)
                    )
                except Exception as publish_error:
                    print(
                        f"Failure marker publication failed: {publish_error}",
                        flush=True,
                    )
            raise

    def read():
        for root in args.root:
            error = optional_json(storage, join(root, META, failed))
            if error:
                raise RuntimeError(f"Main16 coordinator failed: {error['error']}")
        try:
            return frozen(storage, args.root, name, local=local)
        except FileNotFoundError:
            return None

    return wait_for(read, args.timeout)


def checked_budget(storage, roots, template, output):
    parent = frozen(storage, roots, "parent.json")
    budget = frozen(storage, roots, "budget.json", local=output)
    cfg = yaml.safe_load(Path(template).read_text(encoding="utf-8"))
    if (
        budget["parent_sha256"] != parent["sha256"]
        or budget["template_sha256"] != digest(cfg)
        or budget["scientific_source"] != source_fingerprint(scientific_only=True)
    ):
        raise ValueError(
            "Sealed budget/template/source differs; never change a started schedule"
        )
    return budget


def validate_requested_budget(previous, candidate, total_hours, target_steps):
    if target_steps is not None:
        if (
            previous.get("budget_basis") != "explicit_target_updates"
            or previous["steps"] != target_steps
        ):
            raise ValueError("Cannot change a sealed explicit training schedule")
    elif (
        previous.get("budget_basis", "measured_time_budget") != "measured_time_budget"
        or previous["total_hours"] != total_hours
        or previous["steps"] > candidate["steps"]
    ):
        raise ValueError(
            "Capacity cannot fit the immutable time budget; use a new campaign"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=(
            "parent",
            "budget",
            "reuse-budget",
            "restore",
            "template",
            "source",
            "gate",
            "review",
        ),
    )
    p.add_argument("--root", action="append", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--owner-base")
    p.add_argument("--template")
    p.add_argument("--config-output")
    p.add_argument("--capacity-directory")
    p.add_argument("--sp-gate-directory")
    p.add_argument("--reuse-source-root")
    p.add_argument("--reuse-capacity-attempt")
    p.add_argument("--capacity-since", type=float, default=0)
    p.add_argument("--started", type=float, default=0)
    p.add_argument("--total-hours", type=float, default=48)
    p.add_argument("--target-steps", type=int)
    p.add_argument("--step", type=int)
    p.add_argument("--node-rank", type=int, required=True)
    p.add_argument("--attempt-id", required=True)
    p.add_argument("--campaign-id", required=True)
    p.add_argument("--timeout", type=float, default=21600)
    p.add_argument("--require-existing", action="store_true")
    p.add_argument("--require-review", action="store_true")
    p.add_argument("--backend", default="auto")
    args = p.parse_args()
    if (
        len(set(args.root)) != 2
        or not 0 <= args.node_rank < 8
        or not positive(args.timeout)
    ):
        p.error("Main16 requires two independent roots and node_rank0..7")
    storage = Storage(args.backend)
    if args.action == "parent":

        def parent():
            try:
                return frozen(storage, args.root, "parent.json")
            except FileNotFoundError:
                if args.require_existing:
                    raise
                if args.reuse_source_root:
                    previous = frozen(storage, [args.reuse_source_root], "parent.json")
                    return dict(
                        previous,
                        campaign_id=args.campaign_id,
                        reused_parent_from=args.reuse_source_root,
                    )
                if not args.owner_base:
                    p.error("Parent selection requires owner-base")
                return dict(
                    select_parent(storage, args.owner_base),
                    campaign_id=args.campaign_id,
                )

        result = coordinate(args, storage, "parent.json", parent)
        if result.get("campaign_id") != args.campaign_id:
            raise ValueError("Parent campaign differs")
    elif args.action == "reuse-budget":
        if not args.reuse_source_root or not args.reuse_capacity_attempt:
            p.error("Reuse requires an explicit source run and capacity attempt")
        parent = frozen(storage, args.root, "parent.json")
        namespace = f"reuse/{args.attempt_id}"
        failure_name = f"{namespace}/failure-node{args.node_rank}.json"
        try:
            reports, receipts, proof = read_reuse(
                storage,
                args.reuse_source_root,
                args.reuse_capacity_attempt,
                parent["sha256"],
            )
            # Every node checks its own checkout/runtime before the shared decision.
            candidate = select_budget(
                reports,
                parent["sha256"],
                args.template,
                args.total_hours,
                max(0, time.time() - args.started),
                reuse=proof,
                target_steps=args.target_steps,
            )
            validation_name = f"{namespace}/node{args.node_rank}.json"
            if any(
                optional_json(storage, join(root, META, validation_name)) is not None
                for root in args.root
            ):
                raise ValueError(
                    "Capacity reuse attempt exists; set a fresh CAPACITY_ATTEMPT_ID"
                )
            frozen(
                storage,
                args.root,
                validation_name,
                dict(node=args.node_rank, proof=proof),
                Path(args.output).with_suffix(".reuse.json"),
            )
            frozen(
                storage,
                args.root,
                f"capacity/{args.attempt_id}/node{args.node_rank}.json",
                receipts[args.node_rank],
                Path(args.output).with_suffix(".capacity.json"),
            )
        except Exception as exc:
            failure = dict(error=str(exc))
            if isinstance(exc, CapacityRuntimeMismatch):
                failure["runtime_mismatch"] = exc.details
                print(
                    json.dumps(
                        dict(
                            event="capacity_reuse_runtime_mismatch",
                            node_rank=args.node_rank,
                            **exc.details,
                        )
                    ),
                    flush=True,
                )
            frozen(
                storage,
                args.root,
                failure_name,
                failure,
                Path(args.output).with_suffix(".reuse-failed.json"),
            )
            raise

        def reuse_budget():
            def all_validated():
                for node in range(8):
                    for root in args.root:
                        failed = optional_json(
                            storage,
                            join(root, META, f"{namespace}/failure-node{node}.json"),
                        )
                        if failed:
                            raise RuntimeError(
                                f"Capacity reuse node{node} failed: {failed['error']}"
                            )
                for node in range(8):
                    pair = [
                        optional_json(
                            storage, join(root, META, f"{namespace}/node{node}.json")
                        )
                        for root in args.root
                    ]
                    if any(row is None for row in pair):
                        return None
                    if pair[0] != pair[1] or pair[0] != dict(node=node, proof=proof):
                        raise ValueError(
                            "Capacity reuse node/source/runtime validation differs"
                        )
                return True

            wait_for(all_validated, args.timeout)
            try:
                value = checked_budget(storage, args.root, args.template, args.output)
                validate_requested_budget(
                    value, candidate, args.total_hours, args.target_steps
                )
            except FileNotFoundError:
                value = dict(
                    candidate, campaign_id=args.campaign_id, capacity_reuse=proof
                )
                frozen(storage, args.root, "budget.json", value, args.output)
            return value

        result = coordinate(args, storage, f"{namespace}/budget.json", reuse_budget)
        if result.get("scientific_source") != source_fingerprint(scientific_only=True):
            raise ValueError("Reused budget differs from this node's scientific source")
    elif args.action == "budget":
        parent = frozen(storage, args.root, "parent.json")
        directories = [
            d
            for d in Path(args.capacity_directory).glob("capacity-*")
            if d.is_dir() and d.stat().st_mtime >= args.capacity_since
        ]
        if not directories:
            raise ValueError("No capacity process output from this invocation")
        latest = max(directories, key=lambda d: d.stat().st_mtime)
        reports = [json.loads(f.read_text()) for f in latest.glob("rank*/result.json")]
        if not args.sp_gate_directory:
            raise ValueError(
                "Capacity budget requires the preceding SP equivalence gate"
            )
        for report in reports:
            proof = Path(args.sp_gate_directory) / f"rank_{report['rank']:05d}.json"
            report["sp_gate"] = json.loads(proof.read_text(encoding="utf-8"))
        expected = list(range(args.node_rank * 8, args.node_rank * 8 + 8))
        if sorted(r.get("rank", -1) for r in reports) != expected:
            raise ValueError("Capacity node did not report all8 local ranks")
        # Unique attempt IDs prevent stale receipts from another capacity retry.
        name = f"capacity/{args.attempt_id}/node{args.node_rank}.json"
        if any(
            optional_json(storage, join(r, META, name)) is not None for r in args.root
        ):
            raise ValueError(
                "Capacity attempt already exists; use a fresh CAPACITY_ATTEMPT_ID"
            )
        receipt = dict(node=args.node_rank, reports=reports)
        frozen(
            storage,
            args.root,
            name,
            receipt,
            Path(args.output).with_suffix(".capacity.json"),
        )

        def budget():
            def all_reports():
                rows = []
                for node in range(8):
                    pair = [
                        optional_json(
                            storage,
                            join(
                                root,
                                META,
                                f"capacity/{args.attempt_id}/node{node}.json",
                            ),
                        )
                        for root in args.root
                    ]
                    if any(row is None for row in pair):
                        return None
                    if pair[0] != pair[1] or pair[0].get("node") != node:
                        raise ValueError(
                            "Capacity receipt destinations or node identity disagree"
                        )
                    rows.append(pair[0])
                return [r for row in rows for r in row["reports"]]

            reports = wait_for(all_reports, args.timeout)
            candidate = select_budget(
                reports,
                parent["sha256"],
                args.template,
                args.total_hours,
                max(0, time.time() - args.started),
                target_steps=args.target_steps,
            )
            try:
                previous = checked_budget(
                    storage, args.root, args.template, args.output
                )
                validate_requested_budget(
                    previous, candidate, args.total_hours, args.target_steps
                )
                return previous
            except FileNotFoundError:
                return dict(candidate, campaign_id=args.campaign_id)

        result = coordinate(args, storage, "budget.json", budget)
    elif args.action in ("restore", "template"):
        result = checked_budget(storage, args.root, args.template, args.output)
        if args.target_steps is not None and result["steps"] != args.target_steps:
            raise ValueError(
                "Requested target differs from the sealed training schedule"
            )
        if args.action == "template":
            cfg = yaml.safe_load(Path(args.template).read_text(encoding="utf-8"))
            cfg["train"]["steps"] = result["steps"]
            Path(args.config_output).write_text(
                yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
            )
    elif args.action in ("source", "review"):
        budget = checked_budget(
            storage,
            args.root,
            args.template,
            Path(args.output).with_suffix(".budget.json"),
        )
        roots, _ = original_roots(storage, args.root[0])
        completion = read_complete(storage, roots, 64, 8)
        if completion["step"] != budget["steps"]:
            raise ValueError("Final checkpoint did not reach the immutable budget")
        if args.require_review:
            reviewed_parent(storage, roots, budget["steps"])
        if args.action == "review":
            review(
                storage,
                roots,
                args.config_output,
                args.node_rank,
                args.timeout,
                args.attempt_id,
            )
        result = dict(
            roots=roots,
            sha256=completion["checkpoint"]["sha256"],
            step=completion["step"],
            completion=completion,
        )
    else:
        deadline = time.monotonic() + args.timeout
        while True:
            try:
                result = read_gate(
                    storage, args.root, args.step, 64, time.time() - args.started
                )
                break
            except PromotionRejected:
                raise
            except Exception:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(10)
        exchange_gate(
            storage,
            join(args.root[0], "launcher/campaign", args.campaign_id),
            result,
            args.node_rank,
            8,
            args.output,
            args.timeout,
        )
    atomic_json(args.output, result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
