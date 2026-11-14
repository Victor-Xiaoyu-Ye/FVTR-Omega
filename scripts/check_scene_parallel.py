"""Device gate: trusted 4v center-crop SP1/SP2 plus SP4/SP8 math fixtures.

This disposable diagnostic uses FP32 for the strict numerical comparison. It is
not the native16 BF16 capacity probe, a training run, or quality acceptance.
Only model/train/initialization from --config are read before 16v preparation.
"""

import argparse
import copy
from contextlib import nullcontext
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
import torch.distributed as dist
import yaml
from torch.utils.data import default_collate

from fvtr.data.factory import create_dataset
from fvtr.io.artifacts import atomic_json, sha256
from fvtr.io.npu_checkpoint import load_trusted_cpu
from fvtr.losses import reconstruction_loss
from fvtr.models import build_model
from fvtr.models.full_initialization import (
    initialize_full_model,
    full_model_metadata,
    validate_full_model_source,
)
from fvtr.parallel import create_scene_parallel, shard_scene_batch
from fvtr.parallel.validation import check_fixture
from fvtr.sp_losses import reconstruction_loss_sp
from fvtr.training.longrun import source_fingerprint
from fvtr.training.memory import configure_memory_policy, record_runtime_failure
from fvtr.training.optimizer import build_optimizer
from fvtr.training.runtime import Runtime
from fvtr.training.trainer import move
from sp_gate_adam import capture_update, explain_state_differences
from sp_gate_backward import (
    compare_gradients,
    compare_state_tree,
    require_gate_reports,
)
from sp_gate_compare import close, strict_fp32
from sp_gate_metrics import compare_metrics
from sp_gate_policy import (
    ADAM_POLICY,
    ANGLE_POLICY,
    COMPARISON_POLICY,
    ATOL,
    RTOL,
    GATE_SCHEMA,
    GRADIENT_POLICY,
)
from sp_gate_trace import ForwardTrace


def collective(runtime, label, action, *args, **kwargs):
    value, error = None, None
    try:
        value = action(*args, **kwargs)
    except Exception as exc:
        error = f"rank={runtime.rank} {type(exc).__name__}: {exc}"
    errors = runtime.all_objects(error)
    failed = [error for error in errors if error is not None]
    if failed:
        raise RuntimeError(
            f"{label}: {len(failed)}/{len(errors)} ranks failed; "
            f"first errors: {failed[:3]}; see rank-local diagnostic JSON"
        )
    return value


def cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: cpu(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu(v) for v in value)
    return value


def average_gradients(model, runtime):
    # Diagnostic explicit reducer, mathematically the same world average as DDP.
    # The real DDP bucket/recovery implementation is tested by capacity + pilot.
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.grad is None:
            raise AssertionError(f"Unused trainable tensor: {name}")
        if runtime.world > 1:
            dist.all_reduce(parameter.grad)
            parameter.grad.div_(runtime.world)
        if not bool(torch.isfinite(parameter.grad).all()):
            raise FloatingPointError(f"Nonfinite gradient: {name}")


def one_step(
    model, optimizer, scheduler, batch, runtime, config, parallel=None, trace=None
):
    optimizer.zero_grad(set_to_none=True)
    # No autocast here: compare the unchanged mathematical operation in FP32.
    with trace if trace is not None else nullcontext():
        prediction = model(batch["images"], quality_auxiliary=True)
    weights = config["train"].get("loss_weights")
    if parallel is None:
        loss, metrics, target = reconstruction_loss(
            prediction, batch, weights, pose_metrics=True
        )
    else:
        loss, metrics, target = reconstruction_loss_sp(
            prediction, batch, weights, pose_metrics=True, parallel=parallel
        )
    loss.backward()
    average_gradients(model, runtime)
    result = dict(
        prediction={
            k: cpu(prediction[k])
            for k in (
                "depth",
                "pose_enc",
                "extrinsics",
                "intrinsics",
                "quality_coarse_depth",
            )
        },
        loss=cpu(loss),
        metrics=cpu(metrics),
        scale=cpu(target["scale"]),
    )
    del prediction, loss, metrics, target
    return result


def commit_update(model, optimizer, scheduler, config):
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), config["train"]["gradient_clip"], error_if_nonfinite=True
    )
    update = capture_update(optimizer, norm, config["train"]["gradient_clip"])
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return update


def previous_models(sources):
    """Lazy CPU mmap only for state outliers; reuse the existing local snapshots."""
    cache, result = {}, {}
    for name, (path, digest, wrapped) in sources.items():
        if path not in cache:
            if sha256(path) != digest:
                raise ValueError("Previous diagnostic state bytes changed")
            cache[path] = load_trusted_cpu(path)
        result[name] = cache[path]["model"] if wrapped else cache[path]
    return result


def require_finite_state(report):
    bad = [name for name, row in report["comparisons"].items() if row.get("nonfinite")]
    if bad:
        raise FloatingPointError(f"Nonfinite diagnostic update state: {bad[:3]}")


def save_local(runtime, path, value):
    collective(
        runtime,
        "Disposable diagnostic save",
        lambda: torch.save(cpu(value), path) if runtime.local_rank == 0 else None,
    )
    digest = collective(runtime, "Diagnostic file hash", lambda: sha256(path))
    # Per-node prediction payload differs by scene; weight/gradient equality is
    # checked tensor by tensor, not by comparing node-local paths or files.
    return digest


def verify_prediction(
    result,
    expected,
    gradients,
    model,
    parallel,
    report_path,
    trace,
    *,
    defer_failure=False,
    same_state=True,
):
    report = dict(
        passed=False,
        comparisons={},
        gradients_check_started=False,
        gradients_checked=False,
        gradients_completed=False,
        forward=trace.report(),
        state_relation="common_state" if same_state else "trajectory",
        angle_policy=dict(ANGLE_POLICY),
    )
    errors = []
    pairs = [
        (key, value, expected["result"]["prediction"][key][:, parallel.frame_slice(4)])
        for key, value in result["prediction"].items()
    ]
    pairs += [(key, result[key], expected["result"][key]) for key in ("loss", "scale")]
    try:
        # Finite output/angle failures must not hide the full backward evidence.
        for key, actual, reference in pairs:
            try:
                close(actual, reference, key, differences=report["comparisons"])
            except AssertionError as exc:
                errors.append(str(exc))
        errors.extend(
            compare_metrics(
                result["metrics"],
                expected["result"]["metrics"],
                report["comparisons"],
                views=(
                    expected["result"]["prediction"]["pose_enc"].shape[1]
                    if "pose_enc" in expected["result"]["prediction"]
                    else None
                ),
            )
        )
        if any(row.get("nonfinite") for row in report["comparisons"].values()):
            raise FloatingPointError("Nonfinite SP output/loss/metric/scale comparison")
        if trace.errors or report["forward"]["missing_boundaries"]:
            errors.append(f"Incomplete forward diagnostic: {report['forward']}")
        report["gradients_check_started"] = True
        report["gradients"] = compare_gradients(model, gradients, same_state=same_state)
        report["gradients_completed"] = True
        if report["gradients"]["summary"]["nonfinite"]:
            raise FloatingPointError("Nonfinite SP gradient comparison")
        report["gradients_checked"] = report["gradients"]["passed"]
        if not report["gradients"]["passed"]:
            summary = report["gradients"]["summary"]
            first = {
                name: report["gradients"]["tensors"][name]
                for name in summary["failed_names"][:3]
            }
            errors.append(
                f"{summary['tensors_failed']}/{summary['tensors_checked']} gradient "
                f"tensors failed; details={report_path}; first failures={json.dumps(first)}"
            )
        if errors:
            report["comparison_errors"] = errors
            raise AssertionError(
                f"{len(errors)} output/loss/scale/gradient comparisons failed; "
                f"first boundary={report['forward']['first_outside_tolerance']}; "
                f"details={report_path}; first failure: {errors[0]}"
            )
        report["passed"] = True
    except Exception as exc:
        report["error"] = str(exc)
        if not defer_failure or not isinstance(exc, AssertionError):
            raise
    finally:
        atomic_json(report_path, report)
    return report


def verify_state(
    model,
    optimizer,
    scheduler,
    expected,
    runtime=None,
    *,
    report_path=None,
    defer_failure=False,
    update=None,
    previous=None,
    gradients=None,
    history=None,
):
    exact = runtime is not None
    rows = {}
    for name, value in (
        ("model", model.state_dict()),
        ("optimizer", optimizer.state_dict()),
        ("scheduler", scheduler.state_dict()),
    ):
        if exact:
            close(value, expected[name], name, exact=True)
        else:
            compare_state_tree(
                value, expected[name], name, rows, exact=name == "scheduler"
            )
    if runtime is not None:
        close(
            runtime.rng_state(),
            expected["rng"][runtime.rank],
            "restored.rng",
            exact=True,
        )
    if not exact and update is not None:
        compare_state_tree(
            update["param_groups"],
            expected["update"]["param_groups"],
            "used_update.param_groups",
            rows,
            exact=True,
        )
        explain_state_differences(
            model, optimizer, expected, update, previous, gradients, rows, history
        )
    failed = {name: row for name, row in rows.items() if not row["passed"]}
    report = dict(
        passed=not failed,
        comparisons=rows,
        tensors_failed=len(failed),
        adam_policy=dict(ADAM_POLICY),
        epsilon_explained_parameters=[
            name
            for name, row in rows.items()
            if row.get("acceptance") == "bounded_epsilon_replay"
        ],
        inherited_explained_parameters=[
            name
            for name, row in rows.items()
            if row.get("acceptance") == "bounded_inherited_replay"
        ],
    )
    if update is not None:
        report["update"] = {
            key: value for key, value in update.items() if key != "param_groups"
        }
        report["reference_update"] = {
            key: value
            for key, value in expected["update"].items()
            if key != "param_groups"
        }
    if failed:
        report["error"] = (
            f"{len(failed)} model/Adam/scheduler comparisons failed; "
            f"details={report_path}; first failures={json.dumps(dict(list(failed.items())[:3]))}"
        )
    if report_path is not None:
        atomic_json(report_path, report)
    if failed and not defer_failure:
        raise AssertionError(report["error"])
    return report


def restore_snapshot(model, optimizer, scheduler, runtime, path, digest):
    """Load a hashed predecessor and prove exact state, including per-rank RNG."""
    if sha256(path) != digest:
        raise ValueError("Diagnostic restore bytes changed")
    restored = load_trusted_cpu(path)
    # Release old device moments before loading the reference moments.
    optimizer.state.clear()
    model.load_state_dict(restored["model"], strict=True)
    optimizer.load_state_dict(restored["optimizer"])
    scheduler.load_state_dict(restored["scheduler"])
    runtime.restore_rng(restored["rng"][runtime.rank])
    verify_state(model, optimizer, scheduler, restored, runtime)
    return dict(
        passed=True,
        exact=True,
        sha256=digest,
        components=["model", "optimizer", "scheduler", "rng"],
    )


def compare_update(
    model,
    optimizer,
    scheduler,
    batch,
    runtime,
    config,
    parallel,
    reference,
    output,
    step,
    previous_sources,
    *,
    same_state,
    history=None,
    prefix="",
):
    path, digest, gradient_path, gradient_sha, trace_path, trace_sha = reference
    if sha256(trace_path) != trace_sha:
        raise ValueError("Diagnostic forward reference bytes changed")
    trace = ForwardTrace(
        model, reference=load_trusted_cpu(trace_path), parallel=parallel
    )
    label = f"SP2 {prefix}step{step}"
    result = collective(
        runtime,
        label,
        one_step,
        model,
        optimizer,
        scheduler,
        batch,
        runtime,
        config,
        parallel,
        trace,
    )
    if sha256(path) != digest or sha256(gradient_path) != gradient_sha:
        raise ValueError("Diagnostic reference bytes changed")
    expected = load_trusted_cpu(path)
    gradients = load_trusted_cpu(gradient_path)
    comparison = collective(
        runtime,
        f"{label} outputs/loss/gradients",
        verify_prediction,
        result,
        expected,
        gradients,
        model,
        parallel,
        output / f"{prefix}comparison_step{step}_rank_{runtime.rank:05d}.json",
        trace,
        defer_failure=True,
        same_state=same_state,
    )
    del gradients, result, trace
    update = collective(
        runtime, f"{label} commit", commit_update, model, optimizer, scheduler, config
    )
    state = collective(
        runtime,
        f"{label} Adam/scheduler",
        verify_state,
        model,
        optimizer,
        scheduler,
        expected,
        report_path=output / f"{prefix}state_step{step}_rank_{runtime.rank:05d}.json",
        defer_failure=True,
        update=update,
        previous=lambda: previous_models(previous_sources),
        gradients=comparison.get("gradients"),
        history=history,
    )
    collective(runtime, f"{label} finite state", require_finite_state, state)
    summary = comparison.get("gradients", {}).get("summary")
    if summary is not None:
        summary = dict(summary, failed_names=summary["failed_names"][:3])
    if runtime.rank == 0:
        print(
            "[SP comparison] "
            + json.dumps(
                dict(
                    step=step,
                    arm="common_state" if same_state else "trajectory",
                    gradients=summary,
                    prediction_passed=comparison["passed"],
                    state_passed=state["passed"],
                    epsilon_explained_parameters=state["epsilon_explained_parameters"],
                    inherited_explained_parameters=state[
                        "inherited_explained_parameters"
                    ],
                )
            ),
            flush=True,
        )
    return comparison, state


def trusted_four(config, trusted, runtime, root, output):
    if trusted["data"]["views"] != 4:
        raise ValueError("Trusted comparison requires original four-frame protocol")
    data = {
        k: v
        for k, v in trusted["data"].items()
        if k not in ("view_counts", "view_scene_policy")
    }
    dataset = collective(
        runtime,
        "Trusted four-frame windows",
        lambda: create_dataset(
            split="val", **data, window_manifest=trusted["evaluation"]["windows"]
        ),
    )
    runtime.require_consensus(
        dict(manifest=dataset.fingerprint, windows=dataset.window_fingerprint),
        "Trusted four-frame data",
    )
    # Eight physical ranks on each node share one scene in BOTH diagnostic arms.
    # World averaging therefore has the same eight-scene DP objective in each.
    sample_index = (runtime.rank // int(os.getenv("LOCAL_WORLD_SIZE", "8"))) % len(
        dataset
    )
    batch_cpu = collective(
        runtime,
        "Trusted frame decode",
        lambda: default_collate([dataset[sample_index]]),
    )
    if (
        len(batch_cpu["frame_ids"]) != 4
        or len({tuple(x) for x in batch_cpu["frame_ids"]}) != 4
    ):
        raise ValueError("Trusted gate requires four distinct real frame IDs")
    # This is an algebra/gradient diagnostic, not a capacity or quality result.
    # The full-resolution SP8 probe follows separately with the actual BF16 path.
    height, width = batch_cpu["images"].shape[-2:]
    h, w = 256, 448
    if height < h or width < w:
        raise ValueError("Trusted gate images are smaller than the diagnostic crop")
    top, left = (height - h) // 2, (width - w) // 2
    for key in ("images", "depth", "valid"):
        batch_cpu[key] = batch_cpu[key][
            ..., top : top + h, left : left + w
        ].contiguous()
    batch_cpu["intrinsics"] = batch_cpu["intrinsics"].clone()
    batch_cpu["intrinsics"][..., 0, 2] -= left
    batch_cpu["intrinsics"][..., 1, 2] -= top
    model_config = copy.deepcopy(config["model"])
    model_config["scene_parallel_size"] = (
        2  # explicit diagnostic arm, never changes training config
    )
    # New module initialization must be identical on every diagnostic rank.
    runtime.seed(config["train"]["seed"] - runtime.rank)
    model = collective(
        runtime, "Diagnostic model construction", lambda: build_model(model_config)
    )
    hashes = collective(
        runtime,
        "Base weights",
        lambda: {
            k.removesuffix("_checkpoint") + "_sha256": sha256(v)
            for k, v in model_config.items()
            if k.endswith("_checkpoint")
        },
    )
    metadata, _ = full_model_metadata(
        config["initialization"]["full_model_receipt"], model_config
    )
    validate_full_model_source(metadata, config["initialization"])
    identity = collective(
        runtime,
        "Strict pinned parent",
        initialize_full_model,
        model,
        config["initialization"]["full_model_receipt"],
        model_config,
        hashes,
    )
    model = collective(
        runtime,
        "Diagnostic device load",
        lambda value: value.to(runtime.device).train(),
        model,
    )
    configure_memory_policy(model, config["train"])
    parallel = create_scene_parallel(
        2, local_world_size=int(os.getenv("LOCAL_WORLD_SIZE", "8"))
    )
    model.set_scene_parallel(parallel)
    initial = root / "initial.pt"
    reference_files = []
    optimizer, _ = build_optimizer(model, config["train"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: 1 / (1 + s * 0.1)
    )
    initial_sha = save_local(
        runtime,
        initial,
        dict(
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            rng=runtime.all_objects(runtime.rng_state()),
        ),
    )
    with model.scene_parallel_disabled():
        batch = move(batch_cpu, runtime.device)
        for step in (1, 2):
            trace = ForwardTrace(model)
            result = collective(
                runtime,
                f"SP1 reference step{step}",
                one_step,
                model,
                optimizer,
                scheduler,
                batch,
                runtime,
                config,
                trace=trace,
            )
            trace_path = root / f"forward{step}.pt"
            collective(runtime, "SP1 forward diagnostic capture", trace.require_capture)
            trace_sha = save_local(runtime, trace_path, trace.values)
            del trace
            gradients = {
                n: p.grad for n, p in model.named_parameters() if p.requires_grad
            }
            gradients_path = root / f"grad{step}.pt"
            gradient_sha = save_local(runtime, gradients_path, gradients)
            del gradients
            update = commit_update(model, optimizer, scheduler, config)
            path = root / f"reference{step}.pt"
            digest = save_local(
                runtime,
                path,
                dict(
                    result=result,
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(),
                    update=update,
                    rng=runtime.all_objects(runtime.rng_state()),
                ),
            )
            reference_files.append(
                (path, digest, gradients_path, gradient_sha, trace_path, trace_sha)
            )
        del batch, result
    initial_restore = collective(
        runtime,
        "Exact common initial state",
        restore_snapshot,
        model,
        optimizer,
        scheduler,
        runtime,
        initial,
        initial_sha,
    )
    batch = move(shard_scene_batch(batch_cpu, parallel), runtime.device)
    previous_sources = {
        name: (initial, initial_sha, True) for name in ("actual", "reference")
    }
    step_reports = []
    history = None
    for step, reference in enumerate(reference_files, start=1):
        path, digest = reference[:2]
        reports = compare_update(
            model,
            optimizer,
            scheduler,
            batch,
            runtime,
            config,
            parallel,
            reference,
            output,
            step,
            previous_sources,
            same_state=step == 1,
            history=history,
        )
        step_reports.append(reports)
        history = reports[1] if all(r["passed"] for r in reports) else None
        if step == 1:
            # Save the actual SP2 state, perturb it, and restore it before the next
            # update. A no-op load of untouched state is not a recovery check.
            resume = root / "sp2-resume.pt"
            rng = runtime.all_objects(runtime.rng_state())
            resume_sha = save_local(
                runtime,
                resume,
                dict(
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(),
                    rng=rng,
                ),
            )
            with torch.no_grad():
                next(model.parameters()).zero_()
            optimizer.state.clear()
            scheduler.last_epoch = -99
            runtime.seed(911)
            collective(
                runtime,
                "Exact SP2 restored state",
                restore_snapshot,
                model,
                optimizer,
                scheduler,
                runtime,
                resume,
                resume_sha,
            )
            previous_sources = dict(
                actual=(resume, resume_sha, True), reference=(path, digest, True)
            )
    # The continuous trajectory is now complete. Replay step2 separately from
    # SP1's exact predecessor; never confuse inherited drift with SP algebra.
    path, digest = reference_files[0][:2]
    common_restore = collective(
        runtime,
        "Exact common step2 predecessor",
        restore_snapshot,
        model,
        optimizer,
        scheduler,
        runtime,
        path,
        digest,
    )
    atomic_json(
        output / f"common_state_restore_rank_{runtime.rank:05d}.json",
        dict(initial=initial_restore, step2=common_restore),
    )
    common_step2 = compare_update(
        model,
        optimizer,
        scheduler,
        batch,
        runtime,
        config,
        parallel,
        reference_files[1],
        output,
        2,
        {name: (path, digest, True) for name in ("actual", "reference")},
        same_state=True,
        prefix="common_state_",
    )
    collective(
        runtime,
        "SP2 common-state and trajectory checks",
        require_gate_reports,
        [step_reports[0], common_step2],
        step_reports,
    )
    receipt = dict(
        name="trusted4_sp1_sp2",
        passed=True,
        updates=2,
        precision="fp32",
        gradient_policy=dict(GRADIENT_POLICY),
        adam_policy=dict(ADAM_POLICY),
        comparison_policy=dict(COMPARISON_POLICY),
        angle_policy=dict(ANGLE_POLICY),
        arms=dict(
            common_state=dict(
                passed=True,
                steps=[1, 2],
                shared_step1=True,
                exact_predecessor_restores=[initial_restore, common_restore],
            ),
            trajectory=dict(passed=True, steps=[1, 2], exact_save_restore=True),
        ),
        diagnostic_crop_hw=[h, w],
        full_resolution_capacity=False,
        scene_id=batch_cpu["scene_id"],
        frame_ids=batch_cpu["frame_ids"],
        window_sha256=dataset.window_fingerprint,
        checks=[
            "local_outputs",
            "all_loss_metrics",
            "global_scale",
            "every_trainable_gradient",
            "Adam_parameters_and_moments",
            "scheduler",
            "exact_save_restore_then_next_update",
        ],
        reducer="explicit_world_average; real_DDP_bucket_path_is_separate_capacity_gate",
        initialization=identity["verified_source"]["sha256"],
    )
    del batch, batch_cpu, model, optimizer, scheduler
    gc.collect()
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--trusted-config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cpu", "npu", "cuda"), default="npu")
    parser.add_argument("--fixture", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(
        os.path.expandvars(Path(args.config).read_text(encoding="utf-8"))
    )
    trusted = yaml.safe_load(
        os.path.expandvars(Path(args.trusted_config).read_text(encoding="utf-8"))
    )
    torch.set_num_threads(2)
    rt = Runtime(args.device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / f"rank_{rt.rank:05d}.json"
    stage = "initialization"
    temporary = None
    success = False
    try:
        if report_path.exists():
            raise FileExistsError(
                "Use a fresh gate output directory; never overwrite evidence"
            )
        if (
            not args.fixture
            or rt.world % 8
            or int(os.getenv("LOCAL_WORLD_SIZE", "8")) != 8
        ):
            raise ValueError(
                "Complete gate requires --fixture and complete eight-device nodes"
            )
        if shutil.disk_usage(output).free < 60 * 1024**3:
            raise OSError(
                "Full-model equivalence gate requires 60 GiB disposable local disk space"
            )
        source = source_fingerprint()
        policy = {
            k: v for k, v in cfg["model"].items() if not k.endswith("_checkpoint")
        }
        rt.require_consensus(
            dict(
                source=source,
                policy=policy,
                source_sha256=cfg["initialization"]["expected_source_sha256"],
            ),
            "SP gate identity",
        )
        stage = "strict_fp32_setup"
        precision = collective(rt, stage, strict_fp32, rt.device)
        atomic_json(output / f"precision_rank_{rt.rank:05d}.json", precision)
        rt.require_consensus(precision["after"], "Strict FP32 precision")
        if rt.rank == 0:
            print("[SP precision] " + json.dumps(precision), flush=True)
        if rt.local_rank == 0:
            # The launcher publishes output.parent. Large disposable model/Adam
            # snapshots belong in its already-excluded cache, never in the report
            # directory where its watcher could upload partially written tensors.
            scratch = output.parent / ".checkpoint-cache"
            scratch.mkdir(parents=True, exist_ok=True)
            temporary = tempfile.TemporaryDirectory(prefix="sp-gate-", dir=scratch)
        roots = rt.all_objects(temporary.name if temporary else None)
        root = Path(roots[rt.rank - rt.local_rank])
        stage = "trusted4_sp1_sp2"
        checks = [trusted_four(cfg, trusted, rt, root, output)]
        for size in (4, 8):
            stage = f"fixture_sp{size}"
            parallel = create_scene_parallel(size, local_world_size=8)
            result = check_fixture(parallel, rt)
            checks.append(dict(result, name=stage, passed=True))
        atomic_json(
            report_path,
            dict(
                schema=GATE_SCHEMA,
                rank=rt.rank,
                world_size=rt.world,
                passed=True,
                source_tree=source,
                model_policy=policy,
                source_sha256=cfg["initialization"]["expected_source_sha256"],
                checks=checks,
                tolerances=dict(rtol=RTOL, atol=ATOL),
                gradient_policy=dict(GRADIENT_POLICY),
                adam_policy=dict(ADAM_POLICY),
                comparison_policy=dict(COMPARISON_POLICY),
                angle_policy=dict(ANGLE_POLICY),
                precision_policy=precision,
                device=rt.device.type,
            ),
        )
        rt.barrier()
        success = True
    except Exception as exc:
        atomic_json(
            output / f"failure_rank_{rt.rank:05d}.json",
            dict(
                rank=rt.rank,
                stage=stage,
                passed=False,
                error=f"{type(exc).__name__}: {exc}",
            ),
        )
        # Device failure details are captured by the shared implementation.
        record_runtime_failure(rt, output / f"rank{rt.rank}", exc, phase=stage, step=0)
        raise
    finally:
        # On failure preserve the first evidence and avoid new barriers. Launcher's
        # process-group supervisor terminates peers; no topology/retry fallback.
        if success and temporary is not None:
            temporary.cleanup()
        rt.close()


if __name__ == "__main__":
    main()
