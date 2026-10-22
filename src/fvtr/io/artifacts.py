"""Atomic local artifacts and independently verified checkpoint destinations."""

from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
import uuid

from .storage import Storage, join
from .checkpoint_retention import CheckpointRetention, checkpoint_path


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial." + uuid.uuid4().hex)
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def stage_checked(storage, destination, candidates, expected_sha256=None):
    """A failed primary read/checksum must still try the explicit mirror."""
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for source in dict.fromkeys(filter(None, candidates)):
        tmp = dest.with_name(dest.name + ".partial." + uuid.uuid4().hex)
        try:
            storage.copy(source, str(tmp))
            if not tmp.stat().st_size:
                raise ValueError("Empty artifact")
            if expected_sha256 and sha256(tmp) != expected_sha256:
                raise ValueError("SHA256 mismatch")
            os.replace(tmp, dest)
            return source
        except Exception as exc:
            errors.append(dict(source=source, error=str(exc)))
            tmp.unlink(missing_ok=True)
    raise IOError(f"No valid artifact candidate: {errors}")


class Publisher:
    """Synchronize a stable local snapshot; publish checkpoint pointers last.

    Remote objects are immutable by step. A pointer is committed only after its
    checkpoint was uploaded. Resume verifies content SHA256 before deserializing.
    Local staging is not counted as one of the two remote destinations.
    """

    def __init__(
        self, source, destinations, storage=None, interval=60, local_keep_last=None
    ):
        self.source = Path(source)
        self.source.mkdir(parents=True, exist_ok=True)
        self.destinations = list(dict.fromkeys(filter(None, destinations)))
        self.storage = storage or Storage()
        self.interval = interval
        self.lock = threading.RLock()
        self.publish_lock = threading.Lock()
        self.stop_event = threading.Event()
        self._periodic_cancel = threading.Event()
        self._publication_context = threading.local()
        self.thread = None
        self.ledger = {}
        self.last_errors = []
        self.verified_checkpoints = {}
        self.retention = (
            CheckpointRetention(self.source, local_keep_last, atomic_json)
            if local_keep_last is not None
            else None
        )
        if self.retention and len(self.destinations) != 2:
            raise ValueError("Local retention requires exactly two destinations")
        self.health_lock = threading.Lock()
        self.health_state = dict(
            started_unix=time.time(),
            last_success_unix=None,
            active_since_unix=None,
            failure_since_unix=None,
            errors=[],
        )

    def health(self):
        with self.health_lock:
            return dict(
                self.health_state,
                thread_alive=self.thread.is_alive() if self.thread else None,
            )

    def _health_update(self, **changes):
        with self.health_lock:
            self.health_state.update(changes)
            atomic_json(self.source / "publication_health.json", self.health_state)

    def raise_if_unhealthy(self, max_pending_seconds=900):
        if max_pending_seconds <= 0:
            raise ValueError("max_pending_seconds must be positive")
        health = self.health()
        if health["thread_alive"] is False and not self.stop_event.is_set():
            raise IOError("Publication thread exited unexpectedly")
        pending = [
            health[key]
            for key in ("active_since_unix", "failure_since_unix")
            if health[key] is not None
        ]
        if pending and time.time() - min(pending) > max_pending_seconds:
            raise IOError("Publication has exceeded its allowed pending interval")
        return health

    def publish(self):
        with self.publish_lock:
            self._health_update(active_since_unix=time.time())
            try:
                self._publish()
            except Exception as exc:
                self._health_update(
                    active_since_unix=None,
                    failure_since_unix=self.health()["failure_since_unix"]
                    or time.time(),
                    errors=[str(exc)],
                )
                raise
            else:
                self._health_update(
                    active_since_unix=None,
                    failure_since_unix=None,
                    last_success_unix=time.time(),
                    errors=[],
                )

    def flush(self):
        """Synchronously publish and verify both destinations or raise."""
        self.publish()

    def _check_publication_cancelled(self):
        cancel = getattr(self._publication_context, "cancel", None)
        if cancel is not None and cancel.is_set():
            raise TimeoutError(
                "Publication shutdown timed out; final dual publication is NOT "
                "confirmed. Exit this process."
            )

    def _publish(self):
        errors = []
        non_io_errors = []
        files = []
        staging = self.source / ".publication"
        staging.mkdir(exist_ok=True)
        # Same-filesystem hard links preserve immutable checkpoints without
        # copying gigabytes each interval. Network I/O never holds writer lock.
        with tempfile.TemporaryDirectory(dir=staging) as temp:
            with self.lock:
                for path in list(self.source.rglob("*")):
                    if (
                        not path.is_file()
                        or ".partial" in path.name
                        or path.name
                        in ("publication_status.json", "publication_health.json")
                    ):
                        continue
                    relative = path.relative_to(self.source).as_posix()
                    if relative.startswith(
                        (
                            "resume/",
                            "workers/",
                            "launcher/",
                            ".publication/",
                            ".checkpoint-cache/",
                        )
                    ):
                        continue
                    stat = path.stat()
                    stamp = (stat.st_size, stat.st_mtime_ns)
                    if all(
                        self.ledger.get(d, {}).get(relative) == stamp
                        for d in self.destinations
                    ):
                        continue
                    snapshot = Path(temp) / relative
                    snapshot.parent.mkdir(parents=True, exist_ok=True)
                    if path.suffix == ".pt":
                        try:
                            os.link(path, snapshot)
                        except OSError:
                            shutil.copyfile(path, snapshot)
                    else:
                        shutil.copyfile(path, snapshot)
                    files.append((relative, snapshot, stamp))
            files.sort(
                key=lambda item: (
                    item[0].endswith(
                        (
                            "latest.json",
                            "best.json",
                            "final.json",
                            "best_depth.json",
                            "best_pose.json",
                        )
                    ),
                    item[0],
                )
            )
            for dest in self.destinations:
                self._check_publication_cancelled()
                saved = self.ledger.setdefault(dest, {})
                operation, relative, target = "snapshot", None, dest
                try:
                    for rel, path, stamp in files:
                        self._check_publication_cancelled()
                        if saved.get(rel) == stamp:
                            continue
                        relative, target = rel, join(dest, rel)
                        operation = "local_checkpoint_verification"
                        expected = None
                        if rel.startswith("checkpoints/") and path.suffix == ".pt":
                            expected = dict(
                                sha256=sha256(path), bytes=path.stat().st_size
                            )
                            owned = (
                                self.retention.entries.get(rel)
                                if self.retention
                                else None
                            )
                            if owned and any(
                                expected[key] != owned["pointer"][key]
                                for key in expected
                            ):
                                raise IOError(
                                    f"Local immutable checkpoint changed: {rel}"
                                )
                        operation = "copy"
                        self.storage.copy(str(path), target)
                        self._check_publication_cancelled()
                        if expected is not None:
                            operation = "checkpoint_readback"
                            actual = self.storage.checksum(target)
                            self._check_publication_cancelled()
                            if actual != expected:
                                raise IOError(
                                    f"Published checkpoint checksum differs: {rel}"
                                )
                            self.verified_checkpoints.setdefault(dest, {})[rel] = (
                                expected["sha256"]
                            )
                        saved[rel] = stamp
                except Exception as exc:
                    errors.append(
                        dict(
                            destination=dest,
                            source=str(self.source / relative) if relative else None,
                            path=target,
                            relative_path=relative,
                            operation=operation,
                            error_type=type(exc).__name__,
                            error=str(exc),
                        )
                    )
                    if not isinstance(exc, OSError):
                        non_io_errors.append(exc)
            receipt = dict(
                status="failed" if errors else "synced",
                destinations=self.destinations,
                errors=errors,
                unix_time=time.time(),
                verification="checkpoint bytes and SHA256 verified after copy; pointers published last",
            )
            atomic_json(self.source / "publication_status.json", receipt)
            # Keep upload and comparison tied to this exact publication, even
            # if an external writer mistakenly reuses the local run directory.
            receipt_snapshot = Path(temp) / ".receipt.json"
            atomic_json(receipt_snapshot, receipt)
            receipt_bytes = receipt_snapshot.read_bytes()
            for dest in self.destinations:
                self._check_publication_cancelled()
                target = join(dest, "publication_status.json")
                operation = "receipt_copy"
                try:
                    self.storage.copy(
                        str(receipt_snapshot),
                        target,
                    )
                    self._check_publication_cancelled()
                    operation = "receipt_readback"
                    observed = self.storage.read_control(target)
                    if observed != receipt_bytes:
                        raise IOError(
                            "Publication receipt readback differs: "
                            f"expected_sha256={hashlib.sha256(receipt_bytes).hexdigest()} "
                            f"observed_sha256={hashlib.sha256(observed).hexdigest()} "
                            f"expected_bytes={len(receipt_bytes)} "
                            f"observed_bytes={len(observed)}"
                        )
                except Exception as exc:
                    errors.append(
                        dict(
                            destination=dest,
                            source=str(self.source / "publication_status.json"),
                            path=target,
                            relative_path="publication_status.json",
                            operation=operation,
                            error_type=type(exc).__name__,
                            error=str(exc),
                        )
                    )
                    if not isinstance(exc, OSError):
                        non_io_errors.append(exc)
        self.last_errors = errors
        if errors:
            atomic_json(
                self.source / "publication_status.json",
                dict(receipt, status="failed", errors=errors),
            )
            message = (
                f"Publication failed to {len(errors)} destination operations: "
                + json.dumps(errors, ensure_ascii=False)
            )
            print("[publication failed]", message, flush=True)
            if non_io_errors:
                if hasattr(non_io_errors[0], "add_note"):
                    non_io_errors[0].add_note(message)
                raise non_io_errors[0]
            raise IOError(message)
        self._check_publication_cancelled()
        if self.retention:
            with self.lock:
                self._check_publication_cancelled()
                self.retention.prune(self.verified_checkpoints, self.destinations)

    def start(self):
        def loop():
            self._publication_context.cancel = self._periodic_cancel
            while not self.stop_event.wait(self.interval):
                try:
                    self.publish()
                except Exception as exc:
                    print("[publication retry]", exc, flush=True)

        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()

    def _final_publish(self, deadline=None, cancel=None):
        """Retry I/O failures only, using the caller's remaining close budget."""
        if cancel is not None:
            self._publication_context.cancel = cancel
        try:
            for attempt in range(3):
                self._check_publication_cancelled()
                try:
                    self.publish()
                    return
                except OSError:
                    self._check_publication_cancelled()
                    if attempt == 2:
                        raise
                    delay = 0.25 * 2**attempt
                    if deadline is not None and deadline - time.monotonic() <= delay:
                        raise self._close_timeout("final publication retry", cancel)
                    print(
                        f"[publication retry] final attempt {attempt + 2}/3 "
                        f"after {delay:g}s",
                        flush=True,
                    )
                    if cancel is None:
                        time.sleep(delay)
                    elif cancel.wait(delay):
                        self._check_publication_cancelled()
        finally:
            if cancel is not None:
                del self._publication_context.cancel

    def _close_timeout(self, operation, cancel):
        if cancel is not None:
            cancel.set()
        message = (
            f"Publication shutdown timed out during {operation}; "
            "final dual publication is NOT confirmed. Exit this process."
        )
        self._health_update(close_error=message)
        return TimeoutError(message)

    def close(self, timeout_seconds=None):
        """Stop the periodic worker and perform the final publication.

        A finite timeout bounds both operations together. Timed-out network
        threads remain daemon threads; callers must fail/exit the process, not
        treat the timeout as a durable save or continue training in that process.
        """
        if timeout_seconds is not None and (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("Publication close timeout must be finite and positive")
        self.stop_event.set()
        if timeout_seconds is None:
            if self.thread:
                self.thread.join()
            self._final_publish()
            return

        deadline = time.monotonic() + timeout_seconds

        def wait(thread, operation, cancel):
            thread.join(max(0, deadline - time.monotonic()))
            if thread.is_alive():
                raise self._close_timeout(operation, cancel)

        if self.thread:
            wait(self.thread, "periodic publication", self._periodic_cancel)
        result = []
        cancel = threading.Event()

        def final_publish():
            try:
                self._final_publish(deadline, cancel)
            except BaseException as exc:
                result.append(exc)

        final_thread = threading.Thread(target=final_publish, daemon=True)
        final_thread.start()
        wait(final_thread, "final publication", cancel)
        if result:
            raise result[0]


def save_checkpoint(publisher, state, step, best=False, final=False):
    import torch

    with publisher.lock:
        name = f"checkpoints/step_{step:08d}_{uuid.uuid4().hex[:12]}.pt"
        path = publisher.source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".partial." + uuid.uuid4().hex)
        try:
            torch.save(state, tmp)
            os.replace(tmp, path)
        finally:
            # A failed multi-GB save must not strand a partial file and make
            # every subsequent recovery attempt fail for lack of local space.
            tmp.unlink(missing_ok=True)
        pointer = dict(
            schema="fvtr-checkpoint-v1",
            path=name,
            step=step,
            sha256=sha256(path),
            bytes=path.stat().st_size,
            contract_sha256=state["contract_sha256"],
        )
        if publisher.retention:
            publisher.retention.register(pointer, state)
        atomic_json(publisher.source / "latest.json", pointer)
        if best:
            atomic_json(publisher.source / "best.json", pointer)
        if final:
            atomic_json(publisher.source / "final.json", pointer)
        return pointer


def validate_checkpoint_pointer(pointer, contract_sha256):
    if pointer.get("contract_sha256") != contract_sha256:
        raise ValueError("Resume contract differs")
    if (
        pointer.get("schema") != "fvtr-checkpoint-v1"
        or type(pointer.get("step")) is not int
        or pointer["step"] < 0
        or type(pointer.get("bytes")) is not int
        or pointer["bytes"] <= 0
        or not isinstance(pointer.get("sha256"), str)
        or len(pointer["sha256"]) != 64
        or any(c not in "0123456789abcdef" for c in pointer["sha256"])
    ):
        raise ValueError("Invalid checkpoint pointer")
    checkpoint_path(pointer["path"])
    return dict(pointer)


def select_checkpoint_pointer(storage, roots, contract_sha256):
    """Rank zero selects once; callers broadcast this identity before any load."""
    errors = []
    for root in dict.fromkeys(filter(None, roots)):
        try:
            return validate_checkpoint_pointer(
                json.loads(
                    storage.read_control(join(root, "latest.json"), max_bytes=1024**2)
                ),
                contract_sha256,
            )
        except Exception as exc:
            errors.append(dict(root=root, error=str(exc)))
    raise IOError(f"Cannot pin a resume checkpoint: {errors}")


def restore_checkpoint(
    storage,
    local_dir,
    roots,
    contract_sha256,
    *,
    pinned_pointer=None,
    prepared_path=None,
):
    """Primary output -> persistent mirror. No silent fresh start on failure."""
    import torch

    if prepared_path is not None and pinned_pointer is None:
        raise ValueError("A prepared checkpoint requires a pinned pointer")
    if pinned_pointer is not None:
        pointer = validate_checkpoint_pointer(pinned_pointer, contract_sha256)
        path = (
            Path(prepared_path)
            if prepared_path is not None
            else Path(local_dir) / "resume.pt"
        )
        source = str(path)
        if prepared_path is None:
            source = stage_checked(
                storage,
                path,
                [join(root, pointer["path"]) for root in roots],
                pointer["sha256"],
            )
        if path.stat().st_size != pointer["bytes"] or sha256(path) != pointer["sha256"]:
            raise ValueError(
                "Prepared checkpoint bytes or SHA256 differs from pinned pointer"
            )
        state = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
        if (
            state["contract_sha256"] != contract_sha256
            or state["step"] != pointer["step"]
        ):
            raise ValueError("Checkpoint/pointer contract mismatch")
        atomic_json(Path(local_dir) / "pointer.json", pointer)
        return state, source

    errors = []
    for root in dict.fromkeys(filter(None, roots)):
        try:
            pointer = json.loads(
                storage.read_control(join(root, "latest.json"), max_bytes=1024**2)
            )
            validate_checkpoint_pointer(pointer, contract_sha256)
            path = Path(local_dir) / "resume.pt"
            stage_checked(
                storage, path, [join(root, pointer["path"])], pointer["sha256"]
            )
            # Contains Python/NumPy RNG states. Only trusted own run artifacts are accepted.
            state = torch.load(str(path), map_location="cpu", weights_only=False)
            if (
                state["contract_sha256"] != contract_sha256
                or state["step"] != pointer["step"]
            ):
                raise ValueError("Checkpoint/pointer contract mismatch")
            atomic_json(Path(local_dir) / "pointer.json", pointer)
            return state, root
        except Exception as exc:
            errors.append(dict(root=root, error=str(exc)))
    raise IOError(f"Explicit resume failed; refusing fresh training: {errors}")
