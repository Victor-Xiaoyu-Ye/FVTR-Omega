"""Whole-object checksums must stay bounded and retry from byte zero."""

import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fvtr.io.storage import Storage


MIB = 1024**2
URI = "obs://test-bucket/checkpoints/stage.safetensors"


class RepeatedStream:
    """Generate a large object without storing the full payload anywhere."""

    def __init__(self, size, chunk_limit, tail=b"a", fail_on_call=None):
        self.size = size
        self.chunk_limit = chunk_limit
        self.tail = tail
        self.fail_on_call = fail_on_call
        self.position = 0
        self.requests = []
        self.closed = False

    def read(self, size=-1):
        if self.closed:
            raise AssertionError("Read after stream closure")
        if not 0 < size <= self.chunk_limit:
            raise AssertionError(f"Unbounded or oversized read: {size}")
        self.requests.append(size)
        if len(self.requests) == self.fail_on_call:
            raise IOError("Injected interrupted stream")
        count = min(size, self.size - self.position)
        self.position += count
        if count and self.position == self.size:
            return b"a" * (count - 1) + self.tail
        return b"a" * count

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def repeated_digest(size, tail=b"a"):
    """Reference digest uses independent one-MiB boundaries."""
    digest = hashlib.sha256()
    remaining = size - 1
    while remaining:
        count = min(MIB, remaining)
        digest.update(b"a" * count)
        remaining -= count
    digest.update(tail)
    return digest.hexdigest()


def client_for(kind, streams):
    client = Mock()
    if kind == "mox":
        client.File.side_effect = streams
    else:
        client.getObject.side_effect = [
            SimpleNamespace(status=200, body=SimpleNamespace(response=stream))
            for stream in streams
        ]
    return client


class StorageChecksumTests(unittest.TestCase):
    def test_complete_large_checksum_detects_corruption_after_read_limit(self):
        size = 128 * MIB + 37
        chunk = 3 * MIB + 129
        expected = repeated_digest(size)
        corrupted = repeated_digest(size, tail=b"b")
        self.assertNotEqual(expected, corrupted)
        for kind in ("mox", "obs"):
            with self.subTest(backend=kind):
                good = RepeatedStream(size, chunk)
                bad = RepeatedStream(size, chunk, tail=b"b")
                client = client_for(kind, [good, bad])
                storage = Storage(kind, retries=1)
                with patch.object(storage, "_client", return_value=(kind, client)):
                    result = storage.checksum(URI, chunk_bytes=chunk)
                    changed = storage.checksum(URI, chunk_bytes=chunk)
                self.assertEqual(result, {"sha256": expected, "bytes": size})
                self.assertEqual(changed, {"sha256": corrupted, "bytes": size})
                for stream in (good, bad):
                    self.assertTrue(stream.closed)
                    self.assertEqual(stream.position, size)
                    self.assertGreater(len(stream.requests), 2)
                    self.assertTrue(
                        all(request == chunk for request in stream.requests)
                    )
                if kind == "mox":
                    client.File.assert_called_with(URI, "rb")
                else:
                    client.getObject.assert_called_with(
                        "test-bucket", "checkpoints/stage.safetensors"
                    )

    def test_retry_closes_stream_and_restarts_digest_and_size(self):
        size, chunk = 41, 7
        for kind in ("mox", "obs"):
            with self.subTest(backend=kind):
                interrupted = RepeatedStream(size, chunk, fail_on_call=2)
                replacement = RepeatedStream(size, chunk, tail=b"b")
                client = client_for(kind, [interrupted, replacement])
                storage = Storage(kind, retries=2)
                with (
                    patch.object(storage, "_client", return_value=(kind, client)),
                    patch("fvtr.io.storage.time.sleep") as sleep,
                ):
                    result = storage.checksum(URI, chunk_bytes=chunk)
                self.assertEqual(
                    result,
                    {"sha256": repeated_digest(size, tail=b"b"), "bytes": size},
                )
                self.assertEqual(interrupted.position, chunk)
                self.assertEqual(replacement.position, size)
                self.assertTrue(interrupted.closed)
                self.assertTrue(replacement.closed)
                sleep.assert_called_once_with(0.25)

    def test_exhausted_retries_close_every_remote_stream(self):
        for kind in ("mox", "obs"):
            with self.subTest(backend=kind):
                streams = [RepeatedStream(41, 7, fail_on_call=2) for _ in range(3)]
                client = client_for(kind, streams)
                storage = Storage(kind, retries=3)
                with (
                    patch.object(storage, "_client", return_value=(kind, client)),
                    patch("fvtr.io.storage.time.sleep") as sleep,
                    self.assertRaisesRegex(IOError, "Injected interrupted stream"),
                ):
                    storage.checksum(URI, chunk_bytes=7)
                self.assertEqual(sleep.call_count, 2)
                self.assertTrue(all(stream.closed for stream in streams))
                self.assertTrue(all(stream.position == 7 for stream in streams))

    def test_local_checksum_and_empty_object(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "payload.bin"
            payload = bytes(range(256)) * 17 + b"tail"
            path.write_bytes(payload)
            storage = Storage("local", retries=1)
            with patch.object(storage, "_client", side_effect=AssertionError("No OBS")):
                self.assertEqual(
                    storage.checksum(str(path), chunk_bytes=31),
                    {
                        "sha256": hashlib.sha256(payload).hexdigest(),
                        "bytes": len(payload),
                    },
                )
                path.write_bytes(b"")
                with self.assertRaisesRegex(ValueError, "Empty object"):
                    storage.checksum(str(path))

    def test_chunk_size_requires_positive_integer_before_open(self):
        storage = Storage("local", retries=1)
        with patch.object(storage, "_open_read") as read:
            for invalid in (0, -1, 1.0, "8", None, True, False):
                with self.subTest(chunk_bytes=invalid):
                    with self.assertRaisesRegex(ValueError, "positive integer"):
                        storage.checksum("unused", chunk_bytes=invalid)
            read.assert_not_called()

    def test_read_bytes_keeps_default_128_mib_limit(self):
        # A length-only sentinel proves the limit without allocating 128 MiB.
        class OversizedBody:
            def __len__(self):
                return 128 * MIB + 1

        stream = Mock()
        stream.read.return_value = OversizedBody()
        context = Mock()
        context.__enter__ = Mock(return_value=stream)
        context.__exit__ = Mock(return_value=False)
        storage = Storage("local", retries=1)
        with patch.object(storage, "_open_read", return_value=context):
            with self.assertRaisesRegex(ValueError, "Object exceeds read limit"):
                storage.read_bytes("unused")
        stream.read.assert_called_once_with(128 * MIB + 1)
        context.__exit__.assert_called_once()


if __name__ == "__main__":
    unittest.main()
