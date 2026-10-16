"""Verify every node's WAI content-audit coverage and publish an audit summary."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import atomic_json
from fvtr.io.wai_audit import (
    audit_contract,
    build_audit_context,
    select_shard,
    validate_recipe,
    validate_report_roots,
)
from fvtr.io.wai_audit_reports import AuditReports, canonical_bytes
from fvtr.io.wai_audit_storage import audit_storage
from fvtr.io.wai_repair import fingerprint, safe_relative


def payload_sha256(payload):
    return hashlib.sha256(canonical_bytes(payload)).hexdigest()


def checked_counts(value, label):
    if not isinstance(value, dict) or any(
        not isinstance(key, str) or type(count) is not int or count < 0
        for key, count in value.items()
    ):
        raise ValueError(f"Invalid {label} counts")
    return Counter({key: count for key, count in value.items() if count})


def checked_pointer(pointer, label):
    if not isinstance(pointer, dict):
        raise ValueError(f"Missing immutable {label} pointer")
    sha = pointer.get("sha256")
    if (
        pointer.get("schema") != "fvtr-wai-audit-pointer-v1"
        or not isinstance(sha, str)
        or len(sha) != 64
        or any(c not in "0123456789abcdef" for c in sha)
        or pointer.get("path") != f"objects/{sha}.json"
        or type(pointer.get("bytes")) is not int
        or not 0 < pointer["bytes"] <= 128 * 1024**2
    ):
        raise ValueError(f"Invalid immutable {label} pointer")


def validate_shard(run, summary, contract, names, nodes, rank, job_id):
    """Accept exactly one finished shard, including a legitimately empty shard."""
    expected = dict(
        contract_sha256=fingerprint(contract),
        job_id=job_id,
        nodes=nodes,
        node_rank=rank,
    )
    for label, value in (("run", run), ("summary", summary)):
        if any(value.get(key) != actual for key, actual in expected.items()):
            raise ValueError(f"Node {rank} {label} identity differs")
    assigned = select_shard(names, nodes, rank)
    if (
        run.get("contract") != contract
        or run.get("selected_scenes") != names
        or run.get("selected_scenes_sha256") != fingerprint(names)
        or summary.get("selected_scenes_sha256") != fingerprint(names)
        or run.get("assigned_scenes") != assigned
    ):
        raise ValueError(f"Node {rank} catalog, selection or assignment differs")
    if summary.get("finished") is not True:
        raise ValueError(f"Node {rank} has not finished")
    if summary.get("phase") != "complete" or summary.get("complete") is not True:
        raise RuntimeError(
            f"Node {rank} audit failed or remains incomplete: {summary.get('phase')}"
        )
    if (
        summary.get("training_ready") is not False
        or type(summary.get("assigned")) is not int
        or type(summary.get("processed")) is not int
        or summary["assigned"] != len(assigned)
        or summary["processed"] != len(assigned)
    ):
        raise ValueError(f"Node {rank} audit flags or processed counts differ")
    scenes = summary.get("scenes")
    if not isinstance(scenes, list) or len(scenes) != len(assigned):
        raise ValueError(f"Node {rank} scene coverage differs")
    scene_ids = [scene.get("scene_id") for scene in scenes]
    if len(set(scene_ids)) != len(scene_ids) or sorted(scene_ids) != assigned:
        raise ValueError(f"Node {rank} duplicate, missing or unassigned scene")
    scene_statuses, frame_statuses, categories = Counter(), Counter(), Counter()
    frames_total = 0
    for scene in scenes:
        scene_id = scene["scene_id"]
        if (
            scene.get("complete") is not True
            or scene.get("training_ready") is not False
            or scene.get("status") not in ("content_candidate", "rejected")
        ):
            raise ValueError(f"Scene {scene_id} is not a completed content audit")
        count, terminal = scene.get("frames"), scene.get("terminal_frames")
        if (
            type(count) is not int
            or count < 0
            or type(terminal) is not int
            or terminal != count
        ):
            raise ValueError(f"Scene {scene_id} frame coverage differs")
        statuses = checked_counts(scene.get("statuses"), "frame status")
        reasons = checked_counts(scene.get("category_counts"), "category")
        if sum(statuses.values()) != count or set(statuses) - {
            "content_candidate",
            "rejected",
        }:
            raise ValueError(f"Scene {scene_id} terminal frame counts differ")
        if count and scene["status"] != (
            "rejected" if statuses.get("rejected") else "content_candidate"
        ):
            raise ValueError(f"Scene {scene_id} status disagrees with its frames")
        if reasons.get("io_error") or reasons.get("metadata_changed"):
            raise ValueError(f"Scene {scene_id} contains unfinished input checks")
        if not count and not (
            scene["status"] == "rejected" and reasons.get("invalid_schema")
        ):
            raise ValueError(
                f"Scene {scene_id} empty content audit lacks explicit schema rejection"
            )
        meta_sha = scene.get("metadata_sha256")
        if (
            not isinstance(meta_sha, str)
            or len(meta_sha) != 64
            or any(c not in "0123456789abcdef" for c in meta_sha)
        ):
            raise ValueError(f"Scene {scene_id} metadata identity missing")
        prefix = f"scenes/{scene_id}/{meta_sha}"
        expected_chunks = [
            f"{prefix}/chunks/{start:08d}.json"
            for start in range(0, count, contract["chunk_frames"])
        ]
        if scene.get("summary_path") != f"{prefix}/summary.json":
            raise ValueError(f"Scene {scene_id} chunk catalog differs")
        checked_pointer(scene.get("summary_object"), "scene summary")
        # Node summaries may be compact; the fixed scene object retains the
        # chunk catalog without repeating every chunk in all aggregate reports.
        if "chunks" in scene:
            if scene["chunks"] != expected_chunks:
                raise ValueError(f"Scene {scene_id} chunk catalog differs")
            objects = scene.get("chunk_objects", [])
            if not isinstance(objects, list) or len(objects) != len(expected_chunks):
                raise ValueError(f"Scene {scene_id} immutable chunk catalog differs")
            for path, pointer in zip(expected_chunks, objects):
                checked_pointer(pointer, "chunk")
                if pointer.get("relative") != path:
                    raise ValueError(f"Scene {scene_id} chunk identity differs")
        scene_statuses[scene["status"]] += 1
        frame_statuses.update(statuses)
        categories.update(reasons)
        frames_total += count
    if checked_counts(summary.get("statuses"), "scene status") != scene_statuses:
        raise ValueError(f"Node {rank} scene status totals differ")
    if checked_counts(summary.get("category_counts"), "category") != categories:
        raise ValueError(f"Node {rank} category totals differ")
    return dict(
        scenes=len(assigned),
        frames=frames_total,
        scene_statuses=dict(scene_statuses),
        frame_statuses=dict(frame_statuses),
        category_counts=dict(categories),
    )


def collect_shards(reports, names, nodes, job_id, wait_seconds, *, poll_seconds=5):
    """Wait only for pending nodes; never combine reports from different attempts."""
    deadline = time.monotonic() + wait_seconds
    next_log = 0
    accepted, pending_errors = {}, {}
    while len(accepted) != nodes:
        for rank in range(nodes):
            if rank in accepted:
                continue
            prefix = f"attempts/{job_id}/node{rank}"
            identity = dict(job_id=job_id, nodes=nodes, node_rank=rank)
            try:
                summary = reports.read(
                    f"{prefix}/summary.json", identity, require_both=True
                )
            except IOError as error:
                pending_errors[rank] = str(error)
                # One independently verified failure is enough to stop peers.
                # A successful summary still requires both copies to agree.
                try:
                    partial = reports.read(f"{prefix}/summary.json", identity)
                except IOError:
                    partial = None
                if (
                    partial is not None
                    and partial.get("finished") is True
                    and partial.get("phase") in ("failed", "incomplete")
                ):
                    raise RuntimeError(
                        f"Node {rank} audit failed or remains incomplete: {partial['phase']}"
                    ) from error
                continue
            if (
                summary is not None
                and summary.get("finished") is True
                and summary.get("phase") != "complete"
            ):
                raise RuntimeError(
                    f"Node {rank} audit failed or remains incomplete: {summary.get('phase')}"
                )
            if summary is None or summary.get("finished") is not True:
                pending_errors[rank] = (
                    "Waiting for finished, double-published node report"
                )
                continue
            try:
                run = reports.read(f"{prefix}/run.json", identity, require_both=True)
            except IOError as error:
                pending_errors[rank] = str(error)
                continue
            if run is None:
                pending_errors[rank] = "Waiting for double-published run identity"
                continue
            counts = validate_shard(
                run, summary, reports.contract, names, nodes, rank, job_id
            )
            accepted[rank] = dict(
                node_rank=rank,
                run_path=f"{prefix}/run.json",
                run_sha256=payload_sha256(run),
                summary_path=f"{prefix}/summary.json",
                summary_sha256=payload_sha256(summary),
                **counts,
            )
            pending_errors.pop(rank, None)
        if len(accepted) == nodes:
            break
        now = time.monotonic()
        if now >= deadline:
            raise TimeoutError(f"WAI audit nodes did not finish: {pending_errors}")
        if now >= next_log:
            print(
                json.dumps(
                    dict(
                        event="waiting_for_audit_nodes",
                        completed=len(accepted),
                        nodes=nodes,
                        pending=sorted(pending_errors),
                    )
                ),
                flush=True,
            )
            next_log = now + 30
        time.sleep(min(poll_seconds, deadline - now))
    return [accepted[rank] for rank in range(nodes)]


def aggregate(reports, names, nodes, job_id, node_rank, wait_seconds):
    shards = collect_shards(reports, names, nodes, job_id, wait_seconds)
    scene_statuses, frame_statuses, categories = Counter(), Counter(), Counter()
    for shard in shards:
        scene_statuses.update(shard["scene_statuses"])
        frame_statuses.update(shard["frame_statuses"])
        categories.update(shard["category_counts"])
    result = dict(
        schema="fvtr-wai-audit-global-summary-v1",
        contract_sha256=reports.contract_sha256,
        job_id=job_id,
        nodes=nodes,
        selected_scenes_sha256=fingerprint(names),
        scenes=len(names),
        frames=sum(shard["frames"] for shard in shards),
        audit_complete=True,
        training_ready=False,
        scene_statuses=dict(scene_statuses),
        frame_statuses=dict(frame_statuses),
        category_counts=dict(categories),
        shards=shards,
        scope="content diagnostics only; no training manifest or geometric-alignment approval",
        frame_catalog="Follow fixed node summary hashes to each summary_object and its immutable chunk_objects; no flattened frame catalog is materialized",
    )
    if sum(shard["scenes"] for shard in shards) != len(names):
        raise ValueError("Global scene coverage differs")
    path = f"attempts/{job_id}/global_summary.json"
    if node_rank == 0:
        reports.write(path, result)
    deadline, next_log = time.monotonic() + wait_seconds, 0
    while True:
        try:
            published = reports.read(
                path, dict(job_id=job_id, nodes=nodes), require_both=True
            )
        except IOError:
            published = None
        if published is not None:
            if any(published.get(key) != value for key, value in result.items()):
                raise ValueError("Global summary differs from verified shard reports")
            return published
        now = time.monotonic()
        if now >= deadline:
            raise TimeoutError(
                "Global audit summary was not published to both destinations"
            )
        if now >= next_log:
            print(
                json.dumps(
                    dict(event="waiting_for_global_audit_summary", job_id=job_id)
                ),
                flush=True,
            )
            next_log = now + 30
        time.sleep(min(5, deadline - now))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--local", required=True)
    parser.add_argument("--report-root", action="append", required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument(
        "--backend", choices=("auto", "obs", "mox", "local"), default="auto"
    )
    parser.add_argument("--wait-seconds", type=int, default=86400)
    parser.add_argument("--scene", action="append")
    parser.add_argument("--max-scenes", type=int)
    parser.add_argument("--chunk-frames", type=int, default=32)
    args = parser.parse_args()
    if args.wait_seconds < 1 or args.nodes < 1 or not 0 <= args.node_rank < args.nodes:
        parser.error("Require positive timeout/nodes and valid node rank")
    safe_relative(args.job_id, single=True)
    storage = audit_storage(args.backend)
    recipe = json.loads(Path(args.recipe).read_text(encoding="utf-8"))
    target = validate_recipe(recipe)
    contract = audit_contract(recipe, target, chunk_frames=args.chunk_frames)
    local = Path(args.local) / f"summary-node{args.node_rank}"
    roots = validate_report_roots(target, args.report_root, args.local)
    reports = AuditReports(storage, local, roots, contract)
    reports.preflight(f"attempts/{args.job_id}/node{args.node_rank}/summarizer")
    actual, names = build_audit_context(
        recipe,
        storage,
        scenes=args.scene,
        max_scenes=args.max_scenes,
        chunk_frames=args.chunk_frames,
    )
    if actual != contract:
        raise ValueError("Audit context changed during startup")
    result = aggregate(
        reports, names, args.nodes, args.job_id, args.node_rank, args.wait_seconds
    )
    atomic_json(local / "global_summary.json", result)
    print(
        json.dumps({key: value for key, value in result.items() if key != "shards"}),
        flush=True,
    )


if __name__ == "__main__":
    main()
