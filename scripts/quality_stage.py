"""Pin a stage parent or synchronize a dual-published quality review."""

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import atomic_json, Publisher, validate_checkpoint_pointer
from fvtr.io.storage import Storage, join
from fvtr.training.mvs_report import build_report


def pin_parent(
    storage, roots, expected_sha=None, expected_step=None, *, require_all=False
):
    values = []
    for root in roots:
        path = join(root, "final.json")
        try:
            payload = storage.read_control(path)
        except Exception:
            # New platform allocations have a new OUTPUT_URL. The durable owner
            # copy remains usable; permission/transport failures are not missing.
            if require_all or storage.object_size(path) is not None:
                raise
            continue
        pointer = json.loads(payload)
        validate_checkpoint_pointer(pointer, pointer.get("contract_sha256"))
        if expected_sha and pointer["sha256"] != expected_sha:
            raise ValueError("Parent checkpoint differs from the pinned source")
        if expected_step is not None and pointer["step"] != expected_step:
            raise ValueError("Parent has not completed the configured stage")
        values.append(pointer)
    if not values or any(p != values[0] for p in values):
        raise ValueError("Parent destinations disagree")
    return values[0]


def reviewed_parent(storage, roots, expected_step):
    """Resume measurement on a new allocation after an already completed review."""
    pointer = pin_parent(storage, roots, expected_step=expected_step)
    errors = []
    for root in roots:
        try:
            marker = json.loads(
                storage.read_control(join(root, "review/complete.json"))
            )
            if (
                marker.get("status") != "complete"
                or marker.get("step") != expected_step
                or marker.get("checkpoint_sha256") != pointer["sha256"]
            ):
                raise ValueError(
                    "Review does not identify the completed stage checkpoint"
                )
            return pointer
        except Exception as exc:
            errors.append(str(exc))
    raise ValueError(f"No completed review for measurement retry: {errors}")


def review(storage, roots, output, rank, timeout, attempt="01", campaign=None):
    """All nodes wait under the CPU supervisor; node0 publishes immutable identity."""
    parent = pin_parent(storage, roots, require_all=True)
    identity = {
        "checkpoint_sha256": parent["sha256"],
        "step": parent["step"],
        "attempt": attempt,
    }
    targets = [
        join(root, "review/campaign" if campaign else "review") for root in roots
    ]
    if rank == 0:
        try:
            for marker in ("complete.json", "failed.json"):
                (Path(output) / marker).unlink(missing_ok=True)
            if campaign:
                from fvtr.training.quality_report import build_campaign

                build_campaign(
                    storage,
                    campaign["run_bases"],
                    campaign["id"],
                    output,
                    campaign["measurement_id"],
                )
            else:
                build_report(storage, roots, output, expected_dataset="scannetpp")
            Publisher(output, targets, storage).close(timeout_seconds=1800)
            # Completion follows all report payloads and both publication receipts.
            complete = dict(identity, status="complete")
            atomic_json(Path(output) / "complete.json", complete)
            for root in targets:
                destination = join(root, "complete.json")
                storage.copy(str(Path(output) / "complete.json"), destination)
                if json.loads(storage.read_control(destination)) != complete:
                    raise IOError("Quality report completion readback differs")
        except Exception as exc:
            atomic_json(Path(output) / "failed.json", dict(identity, error=str(exc)))
            for root in targets:
                try:
                    storage.copy(
                        str(Path(output) / "failed.json"), join(root, "failed.json")
                    )
                except Exception as publish_error:  # noqa: BLE001 - preserve original failure.
                    print(
                        f"Quality failure marker publication failed: {type(publish_error).__name__}",
                        flush=True,
                    )
            raise
    deadline = time.monotonic() + timeout
    while True:
        completed = []
        for root in targets:
            try:
                row = json.loads(storage.read_control(join(root, "complete.json")))
                completed.append(row == dict(identity, status="complete"))
            except Exception:
                completed.append(False)
            if not completed[-1]:
                try:
                    failed = json.loads(storage.read_control(join(root, "failed.json")))
                except Exception:
                    failed = None
                if failed and all(failed.get(k) == v for k, v in identity.items()):
                    raise RuntimeError(f"Stage review failed: {failed['error']}")
        if all(completed):
            return identity
        if time.monotonic() >= deadline:
            raise TimeoutError("Stage review did not finish on both destinations")
        time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("pin", "reviewed-parent", "review", "campaign")
    )
    parser.add_argument("--root", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--expected-step", type=int)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=21600)
    parser.add_argument("--attempt-id", default="01")
    parser.add_argument("--campaign-id")
    parser.add_argument("--run-base", action="append")
    parser.add_argument("--measurement-id")
    parser.add_argument("--backend", default="auto")
    args = parser.parse_args()
    storage = Storage(args.backend)
    if args.action in ("pin", "reviewed-parent"):
        if args.action == "reviewed-parent":
            if args.expected_step is None:
                parser.error("Measurement retry requires --expected-step")
            result = reviewed_parent(storage, args.root, args.expected_step)
        else:
            result = pin_parent(
                storage, args.root, args.expected_sha256, args.expected_step
            )
        atomic_json(args.output, result)
    else:
        campaign = None
        if args.action == "campaign":
            if not args.campaign_id or not args.run_base:
                parser.error("Campaign summary requires --campaign-id and --run-base")
            campaign = dict(
                id=args.campaign_id,
                run_bases=args.run_base,
                measurement_id=args.measurement_id,
            )
        result = review(
            storage,
            args.root,
            args.output,
            args.node_rank,
            args.timeout,
            args.attempt_id,
            campaign,
        )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
