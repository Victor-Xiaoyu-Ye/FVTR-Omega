"""Process-start I/O policy for audit writers and their polling readers only."""

import importlib
import json
import os

from .storage import Storage


def audit_storage(backend):
    """Disable MemArts before importing MoXing; never toggle a live cache.

    Reports contain mutable pointers. A dataset-oriented cache cannot be used
    for commit verification or polling. The audit is a standalone process, so
    its one-pass payload reads also use this policy; training is unaffected.
    The installed implementation must confirm the requested mode, and callers
    must run AuditReports.preflight before scanning inputs. Environment values
    alone do not establish read-after-write correctness.
    """
    if backend in ("auto", "mox"):
        os.environ["USE_MEMARTS"] = "0"
        os.environ["USE_MEMARTS_PROXY"] = "0"
        try:
            importlib.import_module("moxing")
        except ModuleNotFoundError as error:
            if backend == "mox" or error.name != "moxing":
                raise
            backend = "obs"
        else:
            file_io = importlib.import_module("moxing.framework.file.file_io")
            # A capability check, not a mutation of a private global. Fail
            # before scanning if a new image changes this implementation.
            if getattr(file_io, "_USE_MEMARTS", None) is not False:
                raise RuntimeError(
                    "Cannot verify MoXing MemArts is disabled for audit reports. "
                    "Start a fresh process with USE_MEMARTS=0 and "
                    "USE_MEMARTS_PROXY=0 before importing moxing; if this persists, "
                    "inspect the installed MoXing cache interface. "
                    "No audit input scan has started."
                )
            backend = "mox"
    print(
        json.dumps(
            dict(
                event="audit_storage_policy",
                backend=backend,
                memarts=False if backend == "mox" else None,
                publication_preflight_required=True,
            )
        ),
        flush=True,
    )
    return Storage(backend, serialize_mox=True)
