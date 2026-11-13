"""Historical evidence reuse preserves provenance and rejects altered copies."""

import hashlib
import json
from pathlib import Path

import pytest
from paper_history import (
    DINO_PIN,
    POOL4_PIN,
    POOL4_SUITE,
    followup_pins,
    proof_digest,
    proof_names,
    reuse_dino,
)
from test_reconstruction_comparison import measurement

from fvtr.io.storage import Storage


def encode(value):
    return json.dumps(value, sort_keys=True).encode()


def setup_history(tmp_path):
    owner = tmp_path / "owner"
    root = owner / "old_measurement"
    doc = measurement()
    doc["model_identity"].update(step=2000, contract_sha256="b" * 64)
    files = {}
    for rank in range(2):
        prefix = "" if rank == 0 else f"workers/rank{rank}/"
        files[prefix + "rank_status.json"] = {
            "rank": rank,
            "status": "complete",
            "unix_time": 100 + rank,
        }
        files[prefix + "publication_status.json"] = {
            "status": "synced",
            "errors": [],
            "unix_time": 104,
            "destinations": ["original-owner", "original-platform"],
        }
    files["launcher/node0/exit.json"] = {"exit_code": 0, "unix_time": 106}
    raw = encode(doc)
    root.mkdir(parents=True)
    (root / "measurement.json").write_bytes(raw)
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(encode(data))
    pin = {
        "phase": "control_dino_native_s3407",
        "run": root.name,
        "measurement_sha256": hashlib.sha256(raw).hexdigest(),
        "proof_sha256": proof_digest(
            {name: encode(data).decode() for name, data in files.items()}
        ),
        "checkpoint_sha256": "a" * 64,
        "step": 2000,
        "world": 2,
        "nodes": 1,
    }
    return owner, root, doc, pin, [str(tmp_path / "new-a"), str(tmp_path / "new-b")]


def refresh_proof(root, pin):
    pin["proof_sha256"] = proof_digest(
        {
            name: (root / name).read_text()
            for name in proof_names(pin["world"], pin["nodes"])
        }
    )


class RecordingStorage(Storage):
    def __init__(self):
        super().__init__("local", retries=1)
        self.reads = []
        self.fail_destination = None

    def read_bytes(self, uri, max_bytes=128 * 1024**2):
        self.reads.append(str(uri))
        return super().read_bytes(uri, max_bytes=max_bytes)

    def copy(self, source, destination):
        if self.fail_destination and str(destination).startswith(self.fail_destination):
            raise OSError("simulated second destination failure")
        return super().copy(source, destination)


def test_reuse_exact_evidence_no_new_run_or_checkpoint_and_cache(tmp_path):
    owner, root, doc, pin, targets = setup_history(tmp_path)
    storage = RecordingStorage()
    actual, evidence = reuse_dino(
        storage, str(owner), tmp_path / "cache", targets, pin=pin
    )
    assert actual == doc
    assert evidence["status"] == "verified_reuse"
    assert evidence["reused"] and not evidence["new_measurement"]
    for target in targets:
        assert {p.name for p in Path(target).iterdir()} == {
            "measurement.json",
            "provenance.json",
        }
        assert (Path(target) / "measurement.json").read_bytes() == (
            root / "measurement.json"
        ).read_bytes()
        proof = json.loads((Path(target) / "provenance.json").read_bytes())
        assert "not independently reread" in proof["interpretation"]
    storage.reads.clear()
    reuse_dino(storage, str(owner), tmp_path / "cache", targets, pin=pin)
    assert not any(path.startswith(str(root)) for path in storage.reads)
    # A fresh collector process can reuse the verified published archive too.
    storage.reads.clear()
    reuse_dino(storage, str(owner), tmp_path / "new-cache", targets, pin=pin)
    assert not any(path.startswith(str(root)) for path in storage.reads)


def test_reviewed_raw_measurement_sha_rejects_changed_result(tmp_path):
    owner, root, doc, pin, targets = setup_history(tmp_path)
    doc["quality"]["2v"]["metrics"]["depth_absrel"] = 0.01
    (root / "measurement.json").write_bytes(encode(doc))
    with pytest.raises(ValueError, match="reviewed SHA256"):
        reuse_dino(Storage("local"), str(owner), tmp_path / "cache", targets, pin=pin)
    assert not Path(targets[0]).exists()


@pytest.mark.parametrize(
    "name,change,error",
    [
        ("workers/rank1/rank_status.json", {"status": "running"}, "rank 1"),
        ("workers/rank1/publication_status.json", {"status": "failed"}, "rank 1"),
        ("workers/rank1/publication_status.json", {"errors": ["failure"]}, "rank 1"),
        ("workers/rank1/publication_status.json", {"unix_time": 1}, "rank 1"),
        ("launcher/node0/exit.json", {"exit_code": 2}, "node 0"),
        ("launcher/node0/exit.json", {"unix_time": 1}, "node 0"),
    ],
)
def test_rejects_incomplete_semantic_proof_even_when_bytes_pinned(
    tmp_path, name, change, error
):
    owner, root, _, pin, targets = setup_history(tmp_path)
    value = json.loads((root / name).read_bytes())
    value.update(change)
    (root / name).write_bytes(encode(value))
    refresh_proof(root, pin)
    with pytest.raises(ValueError, match=error):
        reuse_dino(Storage("local"), str(owner), tmp_path / "cache", targets, pin=pin)


def test_source_receipt_tampering_rejected_by_reviewed_proof_digest(tmp_path):
    owner, root, _, pin, targets = setup_history(tmp_path)
    path = root / "workers/rank1/publication_status.json"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="completion evidence differs"):
        reuse_dino(Storage("local"), str(owner), tmp_path / "cache", targets, pin=pin)


def test_conflicting_destination_never_overwritten(tmp_path):
    owner, _, _, pin, targets = setup_history(tmp_path)
    Path(targets[1]).mkdir()
    conflict = Path(targets[1]) / "measurement.json"
    conflict.write_bytes(b"different")
    with pytest.raises(ValueError, match="destination conflicts"):
        reuse_dino(Storage("local"), str(owner), tmp_path / "cache", targets, pin=pin)
    assert conflict.read_bytes() == b"different"
    assert not Path(targets[0]).exists()


def test_second_destination_failure_cannot_return_success_and_retry_repairs(tmp_path):
    owner, _, _, pin, targets = setup_history(tmp_path)
    storage = RecordingStorage()
    storage.fail_destination = targets[1]
    with pytest.raises(OSError, match="second destination"):
        reuse_dino(storage, str(owner), tmp_path / "cache", targets, pin=pin)
    storage.fail_destination = None
    _, evidence = reuse_dino(storage, str(owner), tmp_path / "cache", targets, pin=pin)
    assert evidence["available_copies"] == 2


def test_corrupt_cached_document_not_silently_repaired(tmp_path):
    owner, _, _, pin, targets = setup_history(tmp_path)
    cache = tmp_path / "cache"
    reuse_dino(Storage("local"), str(owner), cache, targets, pin=pin)
    (cache / "measurement.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="reviewed SHA256"):
        reuse_dino(Storage("local"), str(owner), cache, targets, pin=pin)


def test_duplicate_destinations_rejected(tmp_path):
    owner, _, _, pin, targets = setup_history(tmp_path)
    with pytest.raises(ValueError, match="independent destinations"):
        reuse_dino(
            Storage("local"), str(owner), tmp_path / "cache", [targets[0]] * 2, pin=pin
        )


def test_real_reviewed_export_passes_exact_pins_when_available(tmp_path):
    owner = Path("D:/中转站/fvtr_omega")
    if not (owner / DINO_PIN["run"]).is_dir():
        pytest.skip("Reviewed local export unavailable")
    doc, proof = reuse_dino(
        Storage("local"),
        str(owner),
        tmp_path / "cache",
        [str(tmp_path / "a"), str(tmp_path / "b")],
    )
    assert doc["model_identity"]["step"] == 2000
    assert len(doc["all_ranks"]) == 24
    assert proof["measurement_sha256"] == DINO_PIN["measurement_sha256"]


def test_pool4_reuse_is_explicit_and_bound_to_reviewed_suite():
    assert list(followup_pins("unrelated")) == [DINO_PIN["phase"]]
    with pytest.raises(ValueError, match="belongs to suite"):
        followup_pins("unrelated", reuse_pool4=True)
    assert followup_pins(POOL4_SUITE, True)[POOL4_PIN["phase"]] == POOL4_PIN


def test_real_completed_pool4_evidence_reuses_without_model_execution(tmp_path):
    owner = Path("D:/中转站/fvtr_omega")
    if not (owner / POOL4_PIN["run"]).is_dir():
        pytest.skip("Reviewed local pool4 export unavailable")
    doc, proof = reuse_dino(
        Storage("local"),
        str(owner),
        tmp_path / "pool4",
        [str(tmp_path / "a"), str(tmp_path / "b")],
        pin=POOL4_PIN,
    )
    assert len(doc["all_ranks"]) == 24
    assert doc["model_identity"]["step"] == 2000
    assert proof["measurement_sha256"] == POOL4_PIN["measurement_sha256"]
    assert not proof["new_measurement"]
