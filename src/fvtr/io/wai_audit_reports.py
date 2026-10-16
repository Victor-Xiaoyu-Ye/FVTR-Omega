"""Small checksummed audit commits, shared across node counts and cold restarts."""

import hashlib
import json
import tempfile
import time
import uuid
from pathlib import Path

from .storage import join
from .wai_repair import fingerprint, safe_relative


def canonical_bytes(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def report_pointer(payload):
    raw = canonical_bytes(payload)
    sha = hashlib.sha256(raw).hexdigest()
    return dict(
        schema="fvtr-wai-audit-pointer-v1",
        path=f"objects/{sha}.json",
        sha256=sha,
        bytes=len(raw),
    )


class AuditReports:
    """Publish to both roots independently; a valid mirror can repair a read.

    Objects are immutable, pointers are last. A publication failure stops the
    attempt rather than accumulating uncommitted days of work. Local files are
    scratch only and are never accepted as a replacement for a remote commit.
    """

    def __init__(self, storage, local, roots, contract):
        self.storage = storage
        self.local = Path(local)
        self.local.mkdir(parents=True, exist_ok=True)
        self.contract = contract
        self.contract_sha256 = fingerprint(contract)
        self.roots = [join(root, "contracts", self.contract_sha256) for root in roots]
        if len(set(self.roots)) != 2:
            raise ValueError("Exactly two distinct audit report roots are required")

    def preflight(self, prefix):
        """Exercise missing -> present -> overwritten on both real destinations.

        Use a private probe, leaving prior attempts and resumable chunks intact.
        This also catches metadata negative caching before a long input scan.
        It does not replace SHA/readback checks on every subsequent publication.
        """
        safe_relative(prefix)
        relative = f"{prefix}/io-probes/{uuid.uuid4().hex}.json"
        if self.read(relative, require_both=True) is not None:
            raise IOError("Audit I/O probe unexpectedly already exists")
        for revision in (1, 2):
            value = dict(probe_revision=revision, marker="x" * (revision * 1024))
            pointer = self.write(relative, value)
            checked = self.read(relative, value, require_both=True)
            if checked is None or report_pointer(checked) != pointer:
                raise IOError(
                    f"Audit I/O probe failed: relative={relative}, revision={revision}"
                )
        print(
            json.dumps(dict(event="audit_publication_preflight_passed", path=relative)),
            flush=True,
        )

    def read(self, relative, expected=None, *, require_both=False):
        """Return checked payload or None only when both pointers are absent.

        An I/O error or corrupt/stale payload is never interpreted as a cache
        miss. When one root is bad the other remains independently usable.
        """
        safe_relative(relative)
        candidates, hashes, errors, missing = [], [], [], 0
        for root in self.roots:
            uri = join(root, relative)
            try:
                if self.storage.object_size(uri) is None:
                    missing += 1
                    continue
                pointer = json.loads(self.storage.read_bytes(uri, 64 * 1024))
                sha = pointer["sha256"]
                if (
                    pointer.get("schema") != "fvtr-wai-audit-pointer-v1"
                    or not isinstance(sha, str)
                    or len(sha) != 64
                    or any(c not in "0123456789abcdef" for c in sha)
                    or pointer["path"] != f"objects/{sha}.json"
                    or type(pointer["bytes"]) is not int
                    or not 0 < pointer["bytes"] <= 128 * 1024**2
                ):
                    raise ValueError("Invalid audit pointer")
                raw = self.storage.read_bytes(join(root, pointer["path"]))
                if (
                    len(raw) != pointer["bytes"]
                    or hashlib.sha256(raw).hexdigest() != sha
                ):
                    raise ValueError("Audit report SHA256/size mismatch")
                payload = json.loads(raw)
                identity = dict(expected or {}, contract_sha256=self.contract_sha256)
                if any(payload.get(key) != value for key, value in identity.items()):
                    raise ValueError("Stale audit report identity")
                candidates.append(payload)
                hashes.append(sha)
            except Exception as error:
                errors.append(dict(uri=uri, error=str(error)))
        if (
            require_both
            and candidates
            and (len(candidates) != 2 or len(set(hashes)) != 1)
        ):
            raise IOError(
                f"Audit reports are not identical and verified at both roots: {relative}; {errors}"
            )
        if candidates:
            # A failed double publication can leave one older pointer. Retain
            # the most terminal progress, then the newest diagnostic snapshot.
            return max(
                candidates,
                key=lambda p: (
                    p.get("terminal_frames", 0),
                    p.get("updated_unix_time", 0),
                ),
            )
        if missing == 2:
            return None
        raise IOError(f"No valid audit report candidate for {relative}: {errors}")

    def write(self, relative, value):
        payload = dict(
            value, contract_sha256=self.contract_sha256, updated_unix_time=time.time()
        )
        return self.republish(relative, payload)

    def republish(self, relative, payload):
        """Restore both destinations without changing an immutable report's SHA."""
        safe_relative(relative)
        if payload.get("contract_sha256") != self.contract_sha256:
            raise ValueError("Cannot republish a stale audit contract")
        raw = canonical_bytes(payload)
        if len(raw) > 128 * 1024**2:
            raise ValueError("Audit report exceeds the 128 MiB read/write contract")
        pointer = report_pointer(payload)
        sha = pointer["sha256"]
        pointer_raw = canonical_bytes(pointer)
        errors = []
        with tempfile.TemporaryDirectory(prefix="publish-", dir=self.local) as temp:
            body, marker = Path(temp) / "body.json", Path(temp) / "pointer.json"
            body.write_bytes(raw)
            marker.write_bytes(pointer_raw)
            for root in self.roots:
                for attempt in range(3):
                    try:
                        object_uri = join(root, pointer["path"])
                        self.storage.copy(str(body), object_uri)
                        checked = self.storage.checksum(object_uri)
                        if checked != {"sha256": sha, "bytes": len(raw)}:
                            raise IOError(
                                "Audit object publication SHA256/size mismatch"
                            )
                        self.storage.copy(str(marker), join(root, relative))
                        observed = self.storage.read_bytes(
                            join(root, relative), 64 * 1024
                        )
                        if observed != pointer_raw:
                            raise IOError(
                                f"Audit pointer readback mismatch: relative={relative}, "
                                f"attempt={attempt + 1}/3, "
                                f"expected_sha256={hashlib.sha256(pointer_raw).hexdigest()}, "
                                f"observed_sha256={hashlib.sha256(observed).hexdigest()}, "
                                f"expected_bytes={len(pointer_raw)}, "
                                f"observed_bytes={len(observed)}"
                            )
                        break
                    except Exception as error:
                        if attempt == 2:
                            errors.append(dict(root=root, error=str(error)))
                        else:
                            time.sleep(0.25 * 2**attempt)
        if errors:
            raise IOError(f"Audit double publication failed: {errors}")
        return pointer
