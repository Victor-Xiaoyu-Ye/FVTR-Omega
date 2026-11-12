"""Shared immutable input publication and per-node audit orchestration.

Dataset operations are explicit callbacks; model/data rules remain with each dataset.
"""

import hashlib
import json
import re
import time
from pathlib import Path

from .artifacts import atomic_json, sha256
from .dependencies import prepare_dependencies, read_bundle, verify_local
from .experiment import fingerprint, read_optional_json, resolve_ready, validate_ready
from .storage import Storage, join


def _seal(row):
    value = {key: item for key, item in row.items() if key != "content_sha256"}
    return dict(value, content_sha256=fingerprint(value))


def _checked(row, identity):
    if row.get("identity") != identity or row != _seal(row):
        raise ValueError("Dataset preparation receipt identity/checksum differs")
    return row


def _write_dual(storage, roots, local, relative, row):
    """Attempt every destination independently and verify each with fresh reads."""
    local = Path(local)
    atomic_json(local, row)
    errors = []
    for root in roots:
        uri = join(root, relative)
        try:
            storage.copy(str(local), uri)
            if json.loads(storage.read_control(uri)) != row:
                raise ValueError("Published preparation receipt readback differs")
        except Exception as exc:
            errors.append(dict(root=root, error=str(exc)))
    if errors:
        raise IOError(f"Dataset preparation dual publication failed: {errors}")


def _read_mirrors(
    storage,
    roots,
    relative,
    identity,
    local=None,
    repair=False,
    require_dual=False,
    immutable=False,
):
    found, errors, valid_roots = [], [], []
    local_valid = False
    if local is not None and Path(local).exists():
        try:
            found.append(
                _checked(json.loads(Path(local).read_text(encoding="utf-8")), identity)
            )
            local_valid = True
        except (ValueError, OSError) as exc:
            errors.append(str(exc))
    for root in roots:
        folder, name = relative.rsplit("/", 1)
        try:
            try:
                row = read_optional_json(
                    storage, join(root, folder), name, immutable=immutable
                )
                if row is not None:
                    _checked(row, identity)
            except Exception:
                if not immutable:
                    raise
                # A data cache can retain old corrupt bytes after mirror repair.
                # Recheck failures freshly before repairing or rejecting a copy.
                row = _checked(
                    json.loads(storage.read_control(join(root, relative))), identity
                )
            if row is not None:
                found.append(row)
                valid_roots.append(root)
        except Exception as exc:
            errors.append(str(exc))
    if found:
        if any(row != found[0] for row in found[1:]):
            raise ValueError("Valid Dataset preparation mirrors disagree")
        if repair:
            missing = [root for root in roots if root not in valid_roots]
            if missing:
                _write_dual(storage, missing, local, relative, found[0])
                valid_roots.extend(missing)
            elif not local_valid:
                atomic_json(local, found[0])
        if require_dual and len(valid_roots) != len(roots):
            if errors:
                raise IOError(f"Dataset exchange mirror is invalid: {errors}")
            return None
        return found[0]
    if errors:
        raise IOError(f"No intact Dataset preparation receipt: {errors}")
    return None


def publish_snapshot(
    storage, roots, local, recipe, files, validate_payload, *, reuse_existing=False
):
    local = Path(local)
    bundle = read_bundle(local / "bundle.json", files, "fvtr-experiment-v1")
    verify_local(local, bundle)
    validate_payload(local, recipe)
    digest = sha256(local / "bundle.json")
    ready = dict(
        schema="fvtr-input-ready-v1",
        recipe_sha256=fingerprint(recipe),
        bundle_sha256=digest,
        snapshot="snapshots/" + digest,
    )
    errors = []
    for root in roots:
        try:
            previous = read_optional_json(storage, root, "ready.json")
            if previous is not None and previous != ready:
                raise ValueError("Published Dataset inputs differ; use a new prefix")
            snapshot = join(root, ready["snapshot"])
            entries = bundle["files"] + [dict(path="bundle.json", sha256=digest)]
            known = set()
            if reuse_existing:
                # Do not use a retrying GET/checksum as an existence probe for
                # every unpublished object. LIST is only a reuse hint: present
                # objects and every new/repair copy still require full SHA.
                if snapshot.startswith("obs://") or Path(snapshot).exists():
                    known = {
                        row["uri"].replace("\\", "/")
                        for row in storage.list(snapshot, delimiter="")
                        if not row["directory"]
                    }
                print(
                    f"Input publication: {len(entries)} objects, "
                    f"{len(known)} existing candidates; destination={root}",
                    flush=True,
                )
            started = time.monotonic()
            reused, copied = 0, 0
            for index, item in enumerate(entries, 1):
                uri = join(snapshot, item["path"])
                intact = False
                if reuse_existing and uri.replace("\\", "/") in known:
                    try:
                        intact = storage.checksum(uri)["sha256"] == item["sha256"]
                    except Exception:
                        # Missing/corrupt candidates are repaired, then fully
                        # read back below. No ready marker bypasses payload SHA.
                        pass
                if intact:
                    reused += 1
                else:
                    storage.copy(str(local / item["path"]), uri)
                    if storage.checksum(uri)["sha256"] != item["sha256"]:
                        raise ValueError(
                            f"Dataset immutable snapshot checksum differs: {item['path']}"
                        )
                    copied += 1
                if index % 50 == 0 or index == len(entries):
                    print(
                        f"Input publication verified {index}/{len(entries)}; "
                        f"reused={reused}, copied={copied}, "
                        f"elapsed_seconds={time.monotonic() - started:.1f}; "
                        f"destination={root}",
                        flush=True,
                    )
            marker = local / "input_ready.json"
            atomic_json(marker, ready)
            current = read_optional_json(storage, root, "ready.json")
            if current is not None and current != ready:
                raise ValueError(
                    "Another preparation published different Dataset inputs"
                )
            storage.copy(str(marker), join(root, "ready.json"))
            if json.loads(storage.read_control(join(root, "ready.json"))) != ready:
                raise ValueError("Dataset ready readback differs")
        except Exception as exc:
            errors.append(dict(root=root, error=str(exc)))
    atomic_json(
        local / "input_publication.json",
        dict(status="failed" if errors else "verified", ready=ready, errors=errors),
    )
    if errors:
        raise IOError(f"Dataset input publication failed: {errors}")
    return ready


def stage_snapshot(
    storage, roots, local, recipe, ready, backend, files, validate_payload
):
    validate_ready(ready, fingerprint(recipe))
    prepare_dependencies(
        local,
        [join(root, ready["snapshot"]) for root in roots],
        backend=backend,
        required=files,
        schema="fvtr-experiment-v1",
        bundle_sha256=ready["bundle_sha256"],
    )
    bundle = read_bundle(Path(local) / "bundle.json", files, "fvtr-experiment-v1")
    # Both destinations are mandatory; every node verifies both complete copies.
    for root in roots:
        started = time.monotonic()
        print(
            f"Input snapshot verification: destination={root}, "
            f"objects={len(bundle['files'])}",
            flush=True,
        )
        marker = read_optional_json(storage, root, "ready.json")
        if marker != ready:
            raise IOError(
                "Dataset ready is not present and identical at both destinations"
            )
        remote_bundle = storage.read_control(
            join(root, ready["snapshot"], "bundle.json")
        )
        if hashlib.sha256(remote_bundle).hexdigest() != ready["bundle_sha256"]:
            raise ValueError("Dataset remote bundle checksum differs")
        for index, item in enumerate(bundle["files"], 1):
            if (
                storage.checksum(join(root, ready["snapshot"], item["path"]))["sha256"]
                != item["sha256"]
            ):
                raise ValueError("Dataset remote snapshot payload checksum differs")
            if index % 50 == 0 or index == len(bundle["files"]):
                print(
                    f"Input snapshot verified {index}/{len(bundle['files'])}; "
                    f"elapsed_seconds={time.monotonic() - started:.1f}; "
                    f"destination={root}",
                    flush=True,
                )
    validate_payload(local, recipe)
    atomic_json(Path(local) / "input_ready.json", ready)
    return ready


def prepare_inputs(
    roots,
    local,
    operations,
    recipe,
    nodes=1,
    node_rank=0,
    attempt_id="",
    workers=4,
    timeout=21600,
    backend="auto",
    interval=10,
    storage=None,
):
    """Every node audits modulo scenes, dual-publishes, then verifies ready."""
    import torch

    torch.set_num_threads(1)
    if (
        len(roots) != 2
        or len(set(str(root).rstrip("/") for root in roots)) != 2
        or not 0 <= node_rank < nodes
        or not 1 <= workers <= 32
        or not re.fullmatch(r"[A-Za-z0-9_-]{1,96}", attempt_id)
        or timeout <= 0
    ):
        raise ValueError(
            "Require two distinct roots, valid topology/attempt-id/workers/timeout"
        )
    storage = storage or Storage(backend, serialize_mox=True)
    local = Path(local)
    identity = dict(
        recipe_sha256=fingerprint(recipe), nodes=nodes, attempt_id=attempt_id
    )
    exchange = f"preparation/{fingerprint(recipe)}/{attempt_id}"
    status_name = f"{exchange}/node{node_rank}.json"
    status_file = local / "preparation_status.json"
    audit_failure_path = None

    def write_status(status, **extra):
        _write_dual(
            storage,
            roots,
            status_file,
            status_name,
            _seal(dict(identity=identity, status=status, node_rank=node_rank, **extra)),
        )

    def audit_failure(failure):
        nonlocal audit_failure_path
        # Publish the first fatal scene immediately, before waiting for other
        # futures. A node already waiting for publication must see the failure.
        detail = _seal(dict(identity=identity, node_rank=node_rank, failure=failure))
        relative = f"{exchange}/audit-failures/node{node_rank}.json"
        audit_failure_path = relative
        target = local / "audit_failure.json"
        atomic_json(target, detail)
        message = (
            f"scene={failure.get('scene_id')}; "
            f"{failure.get('error_type', failure.get('kind', 'audit_error'))}: "
            f"{failure.get('error')}; diagnostics={target}"
        )
        print(
            json.dumps(
                dict(
                    event="dataset_audit_failed",
                    node_rank=node_rank,
                    error=message,
                    diagnostic_roots=[join(r, relative) for r in roots],
                ),
                ensure_ascii=False,
            ),
            flush=True,
        )
        _write_dual(storage, roots, target, relative, detail)
        write_status("failed", error=message, diagnostic_path=relative)

    def poll(name):
        deadline = time.monotonic() + timeout
        while True:
            for rank in range(nodes):
                # Status is mutable: mirrors can legitimately be one transition
                # apart. A failed state from either destination always wins.
                for root in roots:
                    status = read_optional_json(
                        storage, join(root, exchange), f"node{rank}.json"
                    )
                    if status is not None:
                        _checked(status, identity)
                        if status.get("status") == "failed":
                            raise RuntimeError(
                                f"Dataset preparation node {rank} failed: {status.get('error')}"
                            )
            result = _read_mirrors(storage, roots, name, identity, require_dual=True)
            if result is not None:
                return result
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for Dataset preparation {name}")
            time.sleep(min(interval, max(0, deadline - time.monotonic())))

    try:
        ready = resolve_ready(storage, roots, fingerprint(recipe))
        if ready is not None:
            # A prior attempt may have published only one mirror. Stage from a
            # valid copy and let the sole leader repair both immutable copies.
            prepare_dependencies(
                local,
                [join(root, ready["snapshot"]) for root in roots],
                backend=backend,
                required=operations.files,
                schema="fvtr-experiment-v1",
                bundle_sha256=ready["bundle_sha256"],
            )
            operations.validate_payload(local, recipe)
            if node_rank == 0:
                ready = operations.publish_snapshot(storage, roots, local, recipe)
                _write_dual(
                    storage,
                    roots,
                    local / "published.json",
                    f"{exchange}/published.json",
                    _seal(dict(identity=identity, ready=ready)),
                )
            else:
                ready = poll(f"{exchange}/published.json")["ready"]
            return operations.stage_snapshot(
                storage, roots, local, recipe, ready, backend
            )
        write_status("auditing")
        index = operations.read_source_index(storage, recipe)
        if hasattr(operations, "bind_audit_failure"):
            operations.bind_audit_failure(audit_failure)
        report = operations.audit_shard(
            storage, roots, local, recipe, node_rank, nodes, workers
        )
        relative = f"{exchange}/report{node_rank}.json"
        _write_dual(
            storage,
            roots,
            local / "report.json",
            relative,
            _seal(dict(identity=identity, report=report, source_index=index)),
        )
        if report["failures"]:
            # Full pixel diagnostics remain in the dual-published node report.
            summaries = [
                {key: row[key] for key in ("scene_id", "error", "kind")}
                for row in report["failures"]
            ]
            raise ValueError(
                f"Dataset source audit failed without exclusions: {summaries}"
            )
        write_status("audited")
        if node_rank == 0:
            reports = [poll(f"{exchange}/report{rank}.json") for rank in range(nodes)]
            if any(item["source_index"] != index for item in reports):
                raise ValueError("Dataset nodes read different source indexes")
            scenes = operations.merge_shards(
                recipe, [item["report"] for item in reports]
            )
            operations.write_payload(local, recipe, index, scenes)
            ready = operations.publish_snapshot(storage, roots, local, recipe)
            _write_dual(
                storage,
                roots,
                local / "published.json",
                f"{exchange}/published.json",
                _seal(dict(identity=identity, ready=ready)),
            )
        else:
            ready = poll(f"{exchange}/published.json")["ready"]
        result = operations.stage_snapshot(
            storage, roots, local, recipe, ready, backend
        )
        write_status("verified", ready=ready)
        return result
    except Exception as exc:
        try:
            write_status(
                "failed",
                error=str(exc),
                **(
                    {"diagnostic_path": audit_failure_path}
                    if audit_failure_path
                    else {}
                ),
            )
        except Exception as publication_error:
            raise RuntimeError(
                f"{exc}; failure broadcast also failed: {publication_error}"
            ) from exc
        raise
