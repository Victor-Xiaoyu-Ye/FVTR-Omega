"""Read each requested object online; never mirror a dataset tree implicitly."""

from __future__ import annotations

import os
import hashlib
from contextlib import contextmanager, nullcontext
from pathlib import Path
import shutil
import threading
import time
from urllib.parse import urlsplit

_MOX_PREPARATION_LOCK = threading.RLock()


def join(root: str, *parts: str) -> str:
    return root.rstrip("/") + "/" + "/".join(str(p).strip("/") for p in parts)


def obs_parts(uri: str) -> tuple[str, str]:
    p = urlsplit(uri)
    if p.scheme != "obs" or not p.netloc or ".." in p.path.split("/"):
        raise ValueError("Expected an absolute OBS object URI without parent traversal")
    return p.netloc, p.path.lstrip("/")


class Storage:
    """Process/thread-local clients; credentials only enter via runtime environment."""

    def __init__(
        self, backend: str = "auto", retries: int = 3, serialize_mox: bool = False
    ):
        if backend not in ("auto", "mox", "obs", "local"):
            raise ValueError(backend)
        if type(retries) is not int or not 1 <= retries <= 10:
            raise ValueError("Storage retries must be an integer in [1, 10]")
        self.backend, self.retries = backend, retries
        # MoXing exposes a process-global file module, not a thread-local client.
        # Preparation threads share its metadata/cache state. SDK clients remain
        # independent; training I/O keeps its existing process-worker behavior.
        self.serialize_mox = serialize_mox
        self._state = threading.local()

    def __getstate__(self):
        return {
            "backend": self.backend,
            "retries": self.retries,
            "serialize_mox": self.serialize_mox,
        }

    def _mox_guard(self):
        return _MOX_PREPARATION_LOCK if self.serialize_mox else nullcontext()

    def __setstate__(self, state):
        self.__init__(**state)

    def _client(self):
        if getattr(self._state, "pid", None) == os.getpid():
            return self._state.kind, self._state.client
        kind = self.backend
        if kind == "auto":
            try:
                import moxing

                kind = "mox"
            except ImportError:
                kind = "obs"
        if kind == "mox":
            import moxing

            client = moxing.file
        elif kind == "obs":
            from obs import ObsClient

            client = ObsClient(
                access_key_id=os.environ["OBS_ACCESS_KEY_ID"],
                secret_access_key=os.environ["OBS_SECRET_ACCESS_KEY"],
                security_token=os.environ.get("OBS_SECURITY_TOKEN"),
                server=os.environ["OBS_ENDPOINT"],
                path_style=True,
                timeout=30,
            )
        else:
            raise ValueError("OBS URI used with local-only backend")
        self._state.kind, self._state.client, self._state.pid = (
            kind,
            client,
            os.getpid(),
        )
        return kind, client

    @staticmethod
    def _checked(response):
        if response.status >= 300:
            raise IOError(f"OBS status={response.status}, code={response.errorCode}")
        return response.body

    @contextmanager
    def _open_read(self, uri: str):
        if not uri.startswith("obs://"):
            with open(uri, "rb") as stream:
                yield stream
            return
        kind, client = self._client()
        if kind == "mox":
            with self._mox_guard(), client.File(uri, "rb") as stream:
                yield stream
        else:
            body = self._checked(client.getObject(*obs_parts(uri)))
            stream = body.response
            try:
                yield stream
            finally:
                stream.close()

    def read_bytes(self, uri: str, max_bytes: int = 128 * 1024**2) -> bytes:
        for attempt in range(self.retries):
            try:
                with self._open_read(uri) as stream:
                    body = stream.read(max_bytes + 1)
                if len(body) > max_bytes:
                    raise ValueError(f"Object exceeds read limit: {uri}")
                if not body:
                    raise ValueError(f"Empty object: {uri}")
                return body
            except Exception:
                if attempt + 1 == self.retries:
                    raise
                time.sleep(0.25 * 2**attempt)
        raise AssertionError("Unreachable")

    def read_control(self, uri: str, max_bytes: int = 128 * 1024**2) -> bytes:
        """Read mutable metadata without sharing the training data cache.

        MoXing has no verified public per-read cache bypass in the cluster
        version. Each control read uses a bounded, isolated process with a
        checked cache policy. Dataset reads and immutable checkpoint streams
        retain their existing behavior. Real remote overwrite probes must pass
        before training; an environment setting alone is not freshness proof.
        """
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("max_bytes must be a positive integer")
        if not uri.startswith("obs://") or self._client()[0] != "mox":
            return self.read_bytes(uri, max_bytes=max_bytes)
        from .fresh_metadata import read_mox_fresh

        for attempt in range(self.retries):
            try:
                return read_mox_fresh(uri, max_bytes)
            except OSError:
                if attempt + 1 == self.retries:
                    raise
                time.sleep(0.25 * 2**attempt)
        raise AssertionError("Unreachable")

    def checksum(self, uri: str, chunk_bytes: int = 8 * 1024**2) -> dict:
        """Read the complete object in bounded chunks, including large weights.

        Byte-returning reads retain their size limit. A failed stream is closed
        and reopened; each retry starts a new digest from byte zero.
        """
        if type(chunk_bytes) is not int or chunk_bytes < 1:
            raise ValueError("chunk_bytes must be a positive integer")
        for attempt in range(self.retries):
            try:
                digest, size = hashlib.sha256(), 0
                with self._open_read(uri) as stream:
                    while block := stream.read(chunk_bytes):
                        digest.update(block)
                        size += len(block)
                if not size:
                    raise ValueError(f"Empty object: {uri}")
                return dict(sha256=digest.hexdigest(), bytes=size)
            except Exception:
                if attempt + 1 == self.retries:
                    raise
                time.sleep(0.25 * 2**attempt)
        raise AssertionError("Unreachable")

    def copy(self, source: str, destination: str) -> None:
        """Retry the same object, never a replacement sample or another key."""
        for attempt in range(self.retries):
            try:
                return self._copy_once(source, destination)
            except Exception:
                if attempt + 1 == self.retries:
                    raise
                time.sleep(0.25 * 2**attempt)

    def _copy_once(self, source: str, destination: str) -> None:
        sr, dr = source.startswith("obs://"), destination.startswith("obs://")
        if not dr:
            Path(destination).parent.mkdir(parents=True, exist_ok=True)
        if not sr and not dr:
            shutil.copyfile(source, destination)
            return
        kind, client = self._client()
        if kind == "mox":
            with self._mox_guard():
                client.copy(source, destination)
        elif sr and not dr:
            self._checked(
                client.getObject(*obs_parts(source), downloadPath=destination)
            )
        elif dr and not sr:
            self._checked(client.putFile(*obs_parts(destination), file_path=source))
        else:
            self._checked(
                client.copyObject(*obs_parts(source), *obs_parts(destination))
            )

    def object_size(self, uri: str) -> int | None:
        """Return object bytes, or None only for a missing object; errors propagate."""
        if not uri.startswith("obs://"):
            try:
                return Path(uri).stat().st_size
            except FileNotFoundError:
                return None
        kind, client = self._client()
        if kind == "mox":
            with self._mox_guard():
                return int(client.get_size(uri)) if client.exists(uri) else None
        response = client.getObjectMetadata(*obs_parts(uri))
        if response.status == 404:
            return None
        return int(self._checked(response).contentLength)

    def list(self, prefix: str, delimiter: str = "/") -> list[dict]:
        if not prefix.startswith("obs://"):
            p = Path(prefix)
            paths = p.iterdir() if delimiter else p.rglob("*")
            return [
                {
                    "uri": x.as_posix(),
                    "directory": x.is_dir(),
                    "size": 0 if x.is_dir() else x.stat().st_size,
                }
                for x in sorted(paths)
            ]
        kind, client = self._client()
        if kind == "mox":
            with self._mox_guard():
                if not client.exists(prefix):
                    return []
                # Preserve OBS directory separators from LIST. Calling is_directory
                # for every entry adds millions of unnecessary metadata requests.
                names = client.list_directory(
                    prefix, recursive=not bool(delimiter), remove_sep=False
                )
            return [
                {
                    "uri": join(prefix, n),
                    "directory": n.endswith("/"),
                    "size": None,
                }
                for n in names
                if n.strip("/")
            ]
        bucket, key = obs_parts(prefix)
        key = key.rstrip("/") + "/"
        marker, rows = "", []
        while True:
            b = self._checked(
                client.listObjects(
                    bucket,
                    prefix=key,
                    marker=marker,
                    delimiter=delimiter,
                    max_keys=1000,
                )
            )
            rows += [
                {"uri": f"obs://{bucket}/{p.prefix}", "directory": True, "size": 0}
                for p in b.commonPrefixs or []
            ]
            rows += [
                {"uri": f"obs://{bucket}/{p.key}", "directory": False, "size": p.size}
                for p in b.contents or []
                if p.key != key
            ]
            if not b.is_truncated:
                return rows
            if not b.next_marker or marker == b.next_marker:
                raise RuntimeError("OBS pagination stalled")
            marker = b.next_marker
