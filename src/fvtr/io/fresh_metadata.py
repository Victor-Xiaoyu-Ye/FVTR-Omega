"""Isolated, bounded MoXing reads for mutable publication metadata only.

The cache switches are a runtime-checked compatibility workaround, not an
official public cache-bypass API. Every read gets a fresh process; dataset
readers keep their existing cache policy and process-local state untouched.
Real destination overwrite/readback preflight remains required.
"""

from __future__ import annotations

import base64
import importlib
import json
import math
import os
import re
import subprocess
import sys
import uuid
from pathlib import Path
from urllib.parse import urlsplit

_FRAME = "FVTR_FRESH_METADATA_V1_"


def _validate(uri, max_bytes):
    parsed = urlsplit(uri) if isinstance(uri, str) else None
    if (
        parsed is None
        or parsed.scheme != "obs"
        or not parsed.netloc
        or not parsed.path.strip("/")
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or ".." in parsed.path.split("/")
    ):
        raise ValueError("Fresh metadata reads require an absolute OBS object URI")
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("max_bytes must be a positive integer")


def _safe_message(error):
    """Keep diagnostic text, never print subprocess logs or credential values."""
    message = str(error)
    for name, value in os.environ.items():
        if value and re.search(
            r"KEY|TOKEN|PASSWORD|SECRET|CREDENTIAL", name, re.IGNORECASE
        ):
            message = message.replace(value, "<redacted>")
    message = re.sub(
        r"(?i)((?:access[_-]?key(?:[_-]?id)?|secret[_-]?(?:access[_-]?)?key|"
        r"security[_-]?token|password|authorization)[\"']?\s*[:=]\s*)"
        r"(?:[\"'][^\"']*[\"']|[^,;\s}\]]+)",
        r"\1<redacted>",
        message,
    )
    return message[:4096]


def _error_kind(error):
    """Normalize MoXing's structured HTTP exception without parsing log text."""
    pending = list(error.args)
    while pending:
        value = pending.pop()
        if isinstance(value, (tuple, list)):
            pending.extend(value)
        elif isinstance(value, dict):
            status = value.get("status")
            code = value.get("errorCode")
            headers = value.get("header", ())
            if not code and isinstance(headers, (tuple, list)):
                for header in headers:
                    if (
                        isinstance(header, (tuple, list))
                        and len(header) == 2
                        and str(header[0]).lower() == "error-code"
                    ):
                        code = header[1]
            if status == 403:
                return "PermissionError"
            if status == 404 or code == "NoSuchKey":
                return "FileNotFoundError"
            if isinstance(status, int) and status >= 400:
                return "OSError"
    return type(error).__name__


def read_mox_fresh(uri: str, max_bytes: int, timeout_seconds: float = 120) -> bytes:
    """Read one object without reusing the caller's MoXing data/metadata cache."""
    _validate(uri, max_bytes)
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError("timeout_seconds must be finite and positive")
    prefix = _FRAME + uuid.uuid4().hex + ":"
    request = json.dumps({"uri": uri, "max_bytes": max_bytes, "prefix": prefix})
    environment = dict(os.environ, USE_MEMARTS="0", USE_MEMARTS_PROXY="0")
    try:
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve())],
            input=request.encode("utf-8"),
            capture_output=True,
            env=environment,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        # subprocess.run kills and reaps its child before raising. Its captured
        # stdout/stderr can contain library logs and must not enter diagnostics.
        raise TimeoutError(
            f"Fresh metadata read exceeded {timeout_seconds:g} seconds"
        ) from None
    lines = result.stdout.decode("utf-8", errors="replace").splitlines()
    replies = [line[len(prefix) :] for line in lines if line.startswith(prefix)]
    if len(replies) != 1:
        raise RuntimeError(
            "Fresh metadata reader returned no unique response "
            f"(exit code {result.returncode})"
        )
    try:
        response = json.loads(replies[0])
    except (TypeError, ValueError):
        raise RuntimeError("Fresh metadata reader returned invalid JSON") from None
    if not isinstance(response, dict):
        raise RuntimeError("Fresh metadata reader returned invalid response")  # noqa: TRY004
    if response.get("ok") is not True:
        # Missing objects count only when the helper ended through its normal
        # error path. A finalizer crash must never be accepted as absence.
        if result.returncode != 1:
            raise RuntimeError(
                "Fresh metadata reader failed outside its error protocol "
                f"(exit code {result.returncode})"
            )
        kind = response.get("error_type", "UnknownError")
        message = response.get("error", "No error message")
        error_class = {
            "FileNotFoundError": FileNotFoundError,
            "PermissionError": PermissionError,
            "OSError": OSError,
            "TimeoutError": TimeoutError,
        }.get(response.get("error_kind", kind), RuntimeError)
        raise error_class(f"Fresh metadata read failed ({kind}): {message}")
    if result.returncode:
        # A successful frame followed by a native finalizer crash is failure.
        raise RuntimeError(
            f"Fresh metadata reader exited unsuccessfully ({result.returncode})"
        )
    try:
        body = base64.b64decode(response["body_base64"], validate=True)
    except (KeyError, TypeError, ValueError):
        raise RuntimeError("Fresh metadata reader returned invalid bytes") from None
    if not body or len(body) > max_bytes:
        raise RuntimeError("Fresh metadata reader returned bytes outside read limits")
    return body


def _child_read(uri, max_bytes):
    _validate(uri, max_bytes)
    # Set before importing MoXing, including when invoked outside the parent API.
    os.environ["USE_MEMARTS"] = "0"
    os.environ["USE_MEMARTS_PROXY"] = "0"
    moxing = importlib.import_module("moxing")
    file_io = importlib.import_module("moxing.framework.file.file_io")
    if getattr(file_io, "_USE_MEMARTS", None) is not False:
        raise RuntimeError(
            "Cannot verify MoXing MemArts is disabled for fresh metadata reads; "
            "inspect the installed MoXing cache interface"
        )
    with moxing.file.File(uri, "rb") as stream:
        body = stream.read(max_bytes + 1)
    if len(body) > max_bytes:
        raise ValueError("Object exceeds fresh metadata read limit")
    if not body:
        raise ValueError("Empty metadata object")
    return body


def _main():
    request = json.load(sys.stdin)
    prefix = request["prefix"]
    try:
        body = _child_read(request["uri"], request["max_bytes"])
        response = {"ok": True, "body_base64": base64.b64encode(body).decode("ascii")}
        code = 0
    except Exception as error:  # noqa: BLE001 - transport SDK errors to the parent
        response = {
            "ok": False,
            "error_type": type(error).__name__,
            "error_kind": _error_kind(error),
            "error": _safe_message(error),
        }
        code = 1
    # The leading newline isolates our frame even if import logs lack a newline.
    print("\n" + prefix + json.dumps(response, ensure_ascii=True), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(_main())
