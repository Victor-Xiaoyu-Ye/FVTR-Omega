"""Atomic local artifacts and independently verified checkpoint destinations."""

from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
import uuid

from .storage import Storage, join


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

    def __init__(self, source, destinations, storage=None, interval=60):
        self.source = Path(source)
        self.source.mkdir(parents=True, exist_ok=True)
        self.destinations = list(dict.fromkeys(filter(None, destinations)))
        self.storage = storage or Storage()
        self.interval = interval
        self.lock = threading.RLock()
        self.publish_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None
        self.ledger = {}
        self.last_errors = []

    def publish(self):
        errors = []
        with self.publish_lock:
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
                            or path.name == "publication_status.json"
                        ):
                            continue
                        relative = path.relative_to(self.source).as_posix()
                        if relative.startswith(
                            ("resume/", "workers/", "launcher/", ".publication/")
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
                    saved = self.ledger.setdefault(dest, {})
                    try:
                        for rel, path, stamp in files:
                            if saved.get(rel) == stamp:
                                continue
                            self.storage.copy(str(path), join(dest, rel))
                            saved[rel] = stamp
                    except Exception as exc:
                        errors.append(dict(destination=dest, error=str(exc)))
                receipt = dict(
                    status="failed" if errors else "synced",
                    destinations=self.destinations,
                    errors=errors,
                    unix_time=time.time(),
                    verification="copy completed; checkpoint SHA256 checked on read",
                )
                atomic_json(self.source / "publication_status.json", receipt)
                for dest in self.destinations:
                    try:
                        self.storage.copy(
                            str(self.source / "publication_status.json"),
                            join(dest, "publication_status.json"),
                        )
                    except Exception as exc:
                        errors.append(dict(destination=dest, error=str(exc)))
            self.last_errors = errors
            if errors:
                atomic_json(
                    self.source / "publication_status.json",
                    dict(receipt, status="failed", errors=errors),
                )
                raise IOError(
                    f"Publication failed to {len(errors)} destination operations"
                )

    def start(self):
        def loop():
            while not self.stop_event.wait(self.interval):
                try:
                    self.publish()
                except Exception as exc:
                    print("[publication retry]", exc, flush=True)

        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()

    def close(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join()
        self.publish()


def save_checkpoint(publisher, state, step, best=False, final=False):
    import torch

    with publisher.lock:
        name = f"checkpoints/step_{step:08d}_{uuid.uuid4().hex[:12]}.pt"
        path = publisher.source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".partial." + uuid.uuid4().hex)
        torch.save(state, tmp)
        os.replace(tmp, path)
        pointer = dict(
            schema="fvtr-checkpoint-v1",
            path=name,
            step=step,
            sha256=sha256(path),
            bytes=path.stat().st_size,
            contract_sha256=state["contract_sha256"],
        )
        atomic_json(publisher.source / "latest.json", pointer)
        if best:
            atomic_json(publisher.source / "best.json", pointer)
        if final:
            atomic_json(publisher.source / "final.json", pointer)
        return pointer


def restore_checkpoint(storage, local_dir, roots, contract_sha256):
    """Primary output -> persistent mirror. No silent fresh start on failure."""
    import torch

    errors = []
    for root in dict.fromkeys(filter(None, roots)):
        try:
            pointer = json.loads(
                storage.read_bytes(join(root, "latest.json"), max_bytes=1024**2)
            )
            if (
                pointer["schema"] != "fvtr-checkpoint-v1"
                or pointer["contract_sha256"] != contract_sha256
            ):
                raise ValueError("Resume contract differs")
            if pointer["path"].startswith("/") or ".." in pointer["path"].split("/"):
                raise ValueError("Invalid checkpoint object path")
            path = Path(local_dir) / "resume.pt"
            stage_checked(
                storage, path, [join(root, pointer["path"])], pointer["sha256"]
            )
            # Contains Python/NumPy RNG states. Only trusted own run artifacts are accepted.
            state = torch.load(path, map_location="cpu", weights_only=False)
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
