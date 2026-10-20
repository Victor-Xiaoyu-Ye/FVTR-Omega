"""Read small run receipts and bounded logs without changing remote artifacts."""

import json
import re

from .storage import join


_SUITE = re.compile(r"^[a-zA-Z0-9_-]+$")
_ERROR = re.compile(
    r"Traceback|\b(?:Error|Exception|PermissionError|OSError|RuntimeError)\b|"
    r"publication (?:retry|failed)|launcher sync retry|Publication failed|"
    r"denied|No space left|Checkpoint publication stalled|ERROR:root|"
    r"errorCode|errorMessage|\bstat:|Source revision:|Launcher:",
    re.IGNORECASE,
)
_STRONG_ERROR = re.compile(
    r"ERROR:root|errorCode|errorMessage|\bstat:|AccessDenied|PermissionError|"
    r"denied|No space left|\"destination\"\s*:|\"operation\"\s*:",
    re.IGNORECASE,
)
_JSON_LIMIT = 2 * 1024**2


def _bookends(indices, budget):
    ordered = sorted(indices)
    if len(ordered) <= budget:
        return set(ordered)
    first = (budget + 1) // 2
    return set(
        ordered[:first] + (ordered[-(budget - first) :] if budget > first else [])
    )


def _selected_lines(raw, limit=150):
    lines = raw.decode("utf-8", errors="replace").splitlines()
    selected = set()
    for index, line in enumerate(lines):
        if _ERROR.search(line):
            selected.update(range(max(0, index - 2), min(len(lines), index + 4)))
    strong = set()
    for index, line in enumerate(lines):
        if _STRONG_ERROR.search(line):
            strong.update(range(max(0, index - 2), min(len(lines), index + 4)))
    headers = _bookends(
        {
            i
            for i, line in enumerate(lines)
            if "Source revision:" in line or "Launcher:" in line
        },
        min(16, limit),
    )
    # Generic retries can flood a log after its only useful backend error.
    # Reserve space for both early/late backend details and the final traceback.
    important = headers | _bookends(strong, min(80, max(0, limit - len(headers))))
    tracebacks = [
        i for i, line in enumerate(lines) if "Traceback (most recent call last)" in line
    ]
    if tracebacks:
        important |= _bookends(
            range(tracebacks[-1], len(lines)), min(40, max(0, limit - len(important)))
        )
    remaining = limit - len(important)
    if remaining:
        important.update(sorted(selected - important)[-remaining:])
    indices = sorted(important)
    return [dict(line=i + 1, text=lines[i][:4000]) for i in indices]


def _fields(value, names):
    if not isinstance(value, dict):
        return {}
    return {
        key: value[key]
        for key in names
        if key in value and isinstance(value[key], (str, int, float, bool, type(None)))
    }


def _metadata(value):
    """Never serialize the full training config, model config or environment."""
    config = value.get("config", {})
    config = config if isinstance(config, dict) else {}
    runtime = config.get("runtime", {})
    result = _fields(
        value, ("rank", "world", "contract_sha256", "session_started_unix")
    )
    result["model"] = _fields(config.get("model"), ("name", "scene_parallel_size"))
    result["train"] = _fields(config.get("train"), ("steps",))
    result["runtime"] = _fields(runtime, ("device", "output_dir", "resume"))
    if isinstance(runtime, dict) and isinstance(runtime.get("destinations"), list):
        result["runtime"]["destinations"] = [
            path for path in runtime["destinations"] if isinstance(path, str)
        ]
    result["source_tree"] = _fields(
        value.get("source_tree"), ("sha256", "files", "version")
    )
    contract = value.get("contract", {})
    if isinstance(contract, dict):
        result["contract"] = _fields(contract, ("schema", "world_size"))
        result["contract"]["train"] = _fields(contract.get("train"), ("steps",))
    return result


def _receipt(value):
    result = _fields(
        value,
        (
            "rank",
            "step",
            "phase",
            "status",
            "exit_code",
            "unix_time",
            "last_success_unix",
            "failure_since_unix",
            "active_since_unix",
            "close_error",
            "verification",
            "schema",
            "path",
            "sha256",
            "bytes",
            "contract_sha256",
        ),
    )
    if isinstance(value.get("destinations"), list):
        result["destinations"] = [
            p for p in value["destinations"] if isinstance(p, str)
        ]
    if isinstance(value.get("errors"), list):
        result["errors"] = [
            _fields(
                error,
                (
                    "destination",
                    "source",
                    "path",
                    "relative_path",
                    "operation",
                    "error_type",
                    "error",
                ),
            )
            if isinstance(error, dict)
            else str(error)[:8000]
            for error in value["errors"][:100]
        ]
    return result


def collect(storage, root, suite_id, max_log_bytes=16 * 1024**2):
    """Inspect four exact suite run paths; no listing, copies or remote writes.

    A missing run.json still permits fixed launcher receipt/log reads, because
    failed publication may have prevented metadata from reaching this root.
    Logs read max_log_bytes + 1 bytes and retain at most 150 context lines.
    This report describes observed receipts; it does not infer a root cause.
    """
    if not isinstance(suite_id, str) or not _SUITE.fullmatch(suite_id):
        raise ValueError("Invalid suite_id")
    if type(max_log_bytes) is not int or not 1 <= max_log_bytes <= 16 * 1024**2:
        raise ValueError("max_log_bytes must be in [1, 16 MiB]")
    report = dict(
        schema="fvtr-run-diagnostics-v1", root=root, suite_id=suite_id, runs=[]
    )
    for prefix in (
        "dl3dv_joint_v9",
        "dl3dv_control_fastvit_s4",
        "dl3dv_control_dino_pool4",
        "dl3dv_control_dino_native",
    ):
        run = dict(
            run_name=f"{prefix}_{suite_id}", receipts={}, logs={}, read_errors=[]
        )
        base = join(root, run["run_name"])
        report["runs"].append(run)

        def read_json(relative):
            uri = join(base, relative)
            try:
                value = json.loads(storage.read_bytes(uri, _JSON_LIMIT))
                if not isinstance(value, dict):
                    raise ValueError("Expected a JSON object")
                return value
            except Exception as error:
                run["read_errors"].append(
                    dict(
                        path=uri,
                        error_type=type(error).__name__,
                        error=str(error)[:8000],
                    )
                )
                return None

        metadata = read_json("run.json")
        run["available"] = metadata is not None
        run["metadata_available"] = metadata is not None
        relatives = []
        if metadata is not None:
            run["metadata"] = _metadata(metadata)
            relatives = ["latest.json", "final.json"]
            relatives += [
                prefix + name
                for prefix in ("", "workers/rank2/")
                for name in (
                    "rank_status.json",
                    "publication_status.json",
                    "publication_health.json",
                )
            ]
        relatives += [
            f"launcher/node{node}/{name}"
            for node in range(3)
            for name in ("exit.json", "publication_status.json")
        ]
        for relative in relatives:
            value = read_json(relative)
            if value is not None:
                run["receipts"][relative] = _receipt(value)
        for node in range(3):
            relative = f"launcher/node{node}/stdout.log"
            uri = join(base, relative)
            try:
                with storage._open_read(uri) as stream:
                    raw = stream.read(max_log_bytes + 1)
                run["logs"][relative] = dict(
                    path=uri,
                    bytes_read=len(raw),
                    prefix_truncated=len(raw) > max_log_bytes,
                    scope="bounded prefix; selected contexts are not a full-log tail",
                    context_lines=_selected_lines(raw[:max_log_bytes]),
                )
            except Exception as error:
                run["read_errors"].append(
                    dict(
                        path=uri,
                        error_type=type(error).__name__,
                        error=str(error)[:8000],
                    )
                )
        run["log_evidence"] = bool(run["logs"])
    return report


def print_report(report):
    """Keep platform logs self-contained even when users cannot open JSON files."""
    for run in report["runs"]:
        print(
            json.dumps(
                dict(
                    event="run_diagnostic_summary",
                    run_name=run["run_name"],
                    available=run["available"],
                    metadata_available=run["metadata_available"],
                    log_evidence=run["log_evidence"],
                    metadata=run.get("metadata"),
                    read_errors=run["read_errors"],
                ),
                ensure_ascii=False,
            ),
            flush=True,
        )
        for relative, value in run["receipts"].items():
            print(
                json.dumps(
                    dict(
                        event="run_diagnostic_receipt",
                        run_name=run["run_name"],
                        path=join(report["root"], run["run_name"], relative),
                        receipt=value,
                    ),
                    ensure_ascii=False,
                ),
                flush=True,
            )
        for value in run["logs"].values():
            print(
                json.dumps(
                    dict(event="run_diagnostic_log", run_name=run["run_name"], **value),
                    ensure_ascii=False,
                ),
                flush=True,
            )
