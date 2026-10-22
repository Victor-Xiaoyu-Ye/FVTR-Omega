"""Verify fresh control-object reads at both output destinations before training."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import time
import uuid

from .artifacts import atomic_json
from .storage import join


def _identity(body):
    return dict(bytes=len(body), sha256=hashlib.sha256(body).hexdigest())


def _missing(exc):
    if isinstance(exc, FileNotFoundError):
        return True
    if not isinstance(exc, OSError) or isinstance(exc, (PermissionError, TimeoutError)):
        return False
    message = str(exc)
    return bool(
        "NoSuchKey" in message
        or re.search(r"\b(?:status|stat|HTTP)[\s:=\"']*404\b", message, re.I)
    )


def check_publication_storage(storage, local_directory, roots):
    """Probe missing/create and same-/different-size overwrites independently.

    The unique, tiny remote probes are retained for audit. Real run artifacts
    are never overwritten. Ordinary reads deliberately cache version A; the
    control-read path must still return exact versions B and C afterwards.
    """
    roots = [str(root).rstrip("/") for root in roots]
    if len(roots) != 2 or len(set(roots)) != 2 or any(not root for root in roots):
        raise ValueError("Publication preflight requires two distinct output roots")
    local = Path(local_directory)
    local.mkdir(parents=True, exist_ok=True)
    report_path = local / "publication_preflight.json"
    probe_id = uuid.uuid4().hex
    payload_directory = local / probe_id
    payload_directory.mkdir()
    versions = {}
    for label, length in (("A", 64), ("B", 64), ("C", 129)):
        body = json.dumps(
            dict(
                schema="fvtr-publication-probe-v1",
                probe_id=probe_id,
                value=label * length,
            ),
            sort_keys=True,
        ).encode("utf-8")
        path = payload_directory / (label + ".json")
        path.write_bytes(body)
        versions[label] = (path, body)
    report = dict(
        schema="fvtr-publication-preflight-v1",
        status="failed",
        probe_id=probe_id,
        started_unix=time.time(),
        roots=roots,
        payloads={label: _identity(body) for label, (_, body) in versions.items()},
        results=[],
        report_path=str(report_path),
    )
    non_io_errors = []
    for root in roots:
        target = join(root, ".publication-preflight", probe_id, "probe.json")
        result = dict(root=root, path=target, status="failed", checks=[])
        operation = "missing_read"
        try:
            try:
                storage.read_control(target, max_bytes=64 * 1024)
            except Exception as exc:
                if not _missing(exc):
                    raise
                result["checks"].append(
                    dict(
                        operation=operation,
                        status="passed",
                        error_type=type(exc).__name__,
                    )
                )
            else:
                raise FileExistsError(
                    "Unique publication probe already exists; refusing to overwrite"
                )
            for label, (path, expected) in versions.items():
                operation = "write_" + label
                storage.copy(str(path), target)
                operation = "read_" + label
                actual = storage.read_control(target, max_bytes=64 * 1024)
                check = dict(
                    operation=operation,
                    status="passed" if actual == expected else "failed",
                    expected=_identity(expected),
                    actual=_identity(actual),
                )
                result["checks"].append(check)
                if actual != expected:
                    raise OSError(
                        f"Publication preflight {operation} bytes differ: {target}"
                    )
                if label == "A":
                    operation = "seed_cached_read_A"
                    cached = storage.read_bytes(target, max_bytes=64 * 1024)
                    result["checks"].append(
                        dict(
                            operation=operation,
                            status="passed" if cached == expected else "failed",
                            expected=_identity(expected),
                            actual=_identity(cached),
                        )
                    )
                    if cached != expected:
                        raise OSError(f"Initial ordinary probe read differs: {target}")
            result["status"] = "passed"
        except Exception as exc:
            result["error"] = dict(
                operation=operation, error_type=type(exc).__name__, error=str(exc)
            )
            if not isinstance(exc, OSError):
                non_io_errors.append(exc)
        report["results"].append(result)
    report["finished_unix"] = time.time()
    report["status"] = (
        "passed"
        if all(row["status"] == "passed" for row in report["results"])
        else "failed"
    )
    atomic_json(report_path, report)
    if report["status"] != "passed":
        failures = [row for row in report["results"] if row["status"] != "passed"]
        message = f"Publication preflight failed; report={report_path}: " + json.dumps(
            failures, ensure_ascii=False
        )
        if non_io_errors:
            if hasattr(non_io_errors[0], "add_note"):
                non_io_errors[0].add_note(message)
            raise non_io_errors[0]
        raise OSError(message)
    return report
