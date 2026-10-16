"""Read-only, resumable WAI content audit; content candidates are not train-ready."""

import argparse
import json
import os
import sys
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.data.wai_audit import decoder_versions
from fvtr.io.wai_audit_storage import audit_storage
from fvtr.io.wai_audit import (
    audit_contract,
    audit_scene,
    build_audit_context,
    select_shard,
    validate_recipe,
    validate_report_roots,
)
from fvtr.io.wai_audit_reports import AuditReports
from fvtr.io.wai_repair import fingerprint, safe_relative


def node_summary(rows, assigned, phase, **identity):
    categories = Counter()
    for row in rows:
        categories.update(row["category_counts"])
    compact = []
    if phase != "running":
        for row in sorted(rows, key=lambda row: row["scene_id"]):
            item = {
                key: value
                for key, value in row.items()
                if key not in ("chunks", "chunk_objects", "scale_diagnostics")
            }
            if "scale_diagnostics" in row:
                diagnostic = row["scale_diagnostics"]
                item["scale_diagnostics"] = dict(
                    object=diagnostic["object"],
                    suspicious_frame_count=len(diagnostic["suspicious_frames"]),
                    median_of_positive_frame_medians=diagnostic[
                        "median_of_positive_frame_medians"
                    ],
                )
            compact.append(item)
    return dict(
        identity,
        phase=phase,
        finished=phase != "running",
        complete=phase == "complete",
        assigned=assigned,
        processed=len(rows),
        statuses=dict(Counter(row["status"] for row in rows)),
        category_counts=dict(categories),
        scenes=compact,
        last_scene=rows[-1]["scene_id"] if rows else None,
        training_ready=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--local", required=True)
    parser.add_argument("--report-root", action="append", required=True)
    parser.add_argument(
        "--backend", choices=("auto", "mox", "obs", "local"), default="auto"
    )
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--job-id", required=True, help="A new shared ID for each attempt"
    )
    parser.add_argument("--scene", action="append")
    parser.add_argument(
        "--max-scenes", type=int, help="Deterministic spread over the selected catalog"
    )
    parser.add_argument("--chunk-frames", type=int, default=32)
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        parser.error("workers must be 1..32")
    select_shard([], args.nodes, args.node_rank)
    safe_relative(args.job_id, single=True)
    for key, value in (
        ("VC_WORKER_NUM", args.nodes),
        ("VC_TASK_INDEX", args.node_rank),
    ):
        if os.environ.get(key) and int(os.environ[key]) != value:
            parser.error(f"Topology disagrees with {key}")
    recipe = json.loads(Path(args.recipe).read_text(encoding="utf-8"))
    target = validate_recipe(recipe)
    roots = validate_report_roots(target, args.report_root, args.local)
    storage = audit_storage(args.backend)
    contract = audit_contract(recipe, target, chunk_frames=args.chunk_frames)
    reports = AuditReports(storage, Path(args.local) / "publication", roots, contract)
    prefix = f"attempts/{args.job_id}/node{args.node_rank}"
    reports.preflight(prefix)
    # A new job ID can reuse all scene chunks, but cannot masquerade as an old
    # attempt whose final summary is already visible to another node.
    if (
        reports.read(f"{prefix}/run.json") is not None
        or reports.read(f"{prefix}/summary.json") is not None
    ):
        raise ValueError("Audit job ID/node already exists; use a new job ID to resume")
    rows, assigned = [], []
    identity = dict(job_id=args.job_id, nodes=args.nodes, node_rank=args.node_rank)
    try:
        reports.write(
            f"{prefix}/summary.json", node_summary(rows, 0, "running", **identity)
        )
        versions = decoder_versions()
        actual, selected = build_audit_context(
            recipe,
            storage,
            scenes=args.scene,
            max_scenes=args.max_scenes,
            chunk_frames=args.chunk_frames,
        )
        if actual != contract:
            raise ValueError("Audit context changed during startup")
        assigned = select_shard(selected, args.nodes, args.node_rank)
        identity["selected_scenes_sha256"] = fingerprint(selected)
        reports.write(
            f"{prefix}/run.json",
            dict(
                identity,
                contract=contract,
                selected_scenes=selected,
                assigned_scenes=assigned,
                decoder_versions=versions,
                start_unix_time=time.time(),
                scope="content diagnostics only; not a training manifest",
            ),
        )
        reports.write(
            f"{prefix}/summary.json",
            node_summary(rows, len(assigned), "running", **identity),
        )
        # Bound the pending queue. A publication/schema failure does not leave
        # thousands of queued scenes running while ThreadPoolExecutor shuts down.
        stop_event = threading.Event()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            iterator = iter(assigned)
            pending = set()

            def submit():
                scene = next(iterator, None)
                if scene is not None:
                    pending.add(
                        pool.submit(
                            audit_scene,
                            storage,
                            reports,
                            target,
                            scene,
                            stop_event=stop_event,
                        )
                    )

            for _ in range(args.workers):
                submit()
            try:
                while pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        row = future.result()
                        rows.append(row)
                        print(
                            json.dumps(
                                {
                                    key: value
                                    for key, value in row.items()
                                    if key not in ("chunks", "chunk_objects")
                                },
                                allow_nan=False,
                            ),
                            flush=True,
                        )
                        reports.write(
                            f"{prefix}/summary.json",
                            node_summary(rows, len(assigned), "running", **identity),
                        )
                        if not row["complete"]:
                            raise RuntimeError(
                                f"Input audit incomplete; retry with a new job ID: scene={row['scene_id']}, status={row['status']}"
                            )
                        submit()
            except BaseException:
                stop_event.set()
                for future in pending:
                    future.cancel()
                raise
        phase = "complete" if all(row["complete"] for row in rows) else "incomplete"
        summary = node_summary(rows, len(assigned), phase, **identity)
        reports.write(f"{prefix}/summary.json", summary)
        print(
            json.dumps(
                {key: value for key, value in summary.items() if key != "scenes"}
            ),
            flush=True,
        )
    except BaseException as error:
        try:
            failed = node_summary(rows, len(assigned), "failed", **identity)
            failed["error"] = f"{type(error).__name__}: {error}"
            reports.write(f"{prefix}/summary.json", failed)
        except Exception as publication_error:
            print(
                f"Final failed summary could not be double-published: {publication_error}",
                file=sys.stderr,
                flush=True,
            )
        raise
    if phase != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
