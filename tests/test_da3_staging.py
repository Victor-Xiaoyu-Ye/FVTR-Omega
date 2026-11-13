"""Exercise offline staging using tiny fixture weights; never fetch real models."""

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from fvtr.paper_eval import da3_assets

PROJECT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "prepare_da3_under_test", PROJECT / "scripts/prepare_da3.py"
)
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)


@pytest.fixture
def weights(tmp_path, monkeypatch):
    root = tmp_path / "weights"
    root.mkdir()
    for name, payload, constant in (
        ("config.json", b'{"model_name":"fixture-only"}', "CONFIG_SHA256"),
        ("model.safetensors", b"tiny-test-fixture-not-model-weights", "WEIGHTS_SHA256"),
    ):
        (root / name).write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        monkeypatch.setattr(prepare, constant, digest)
        monkeypatch.setattr(da3_assets, constant, digest)
    return root


def test_vendor_has_exact_official_bytes():
    inventory = prepare.verify_source(prepare.VENDOR_ROOT)
    assert len(inventory["files"]) == 94
    assert inventory["source_revision"] == da3_assets.SOURCE_REVISION
    assert not (prepare.VENDOR_ROOT / "model.safetensors").exists()


def test_local_sources_and_verified_cache_need_no_remote_reads(tmp_path, weights):
    local = tmp_path / "cache"
    receipt = prepare.stage(local, weights_roots=[str(weights)], backend="local")
    assert receipt["public_network_required"] is False
    assert receipt["files"]["model.safetensors"] == da3_assets.WEIGHTS_SHA256
    assert (local / "SOURCE_LICENSE").is_file()

    class NoReads:
        def copy(self, *args):
            raise AssertionError("A valid cache must not read OBS")

    second = prepare.stage(
        local, weights_roots=["obs://unavailable/models"], storage=NoReads()
    )
    assert second["files"] == receipt["files"]


def test_bad_primary_can_use_explicit_local_mirror(tmp_path, weights):
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "config.json").write_bytes(b"wrong")
    (bad / "model.safetensors").write_bytes(b"wrong")
    receipt = prepare.stage(
        tmp_path / "cache", weights_roots=[str(bad), str(weights)], backend="local"
    )
    assert receipt["files"]["model.safetensors"] == da3_assets.WEIGHTS_SHA256


def test_bad_weights_never_create_ready_receipt(tmp_path, weights):
    (weights / "model.safetensors").write_bytes(b"corrupt")
    local = tmp_path / "cache"
    with pytest.raises(OSError, match="SHA256 mismatch"):
        prepare.stage(local, weights_roots=[str(weights)], backend="local")
    assert not (local / "da3_bundle.json").exists()
    assert not list(local.glob("model.safetensors.partial.*"))


def test_missing_weights_are_not_downloaded(tmp_path):
    with pytest.raises(FileNotFoundError, match="--weights-root"):
        prepare.stage(tmp_path / "cache", backend="local")
    with pytest.raises(OSError, match="No valid artifact"):
        prepare.stage(
            tmp_path / "cache",
            weights_roots=[str(tmp_path / "absent")],
            backend="local",
        )


def test_public_network_weight_source_rejected(tmp_path):
    with pytest.raises(ValueError, match="public network is disabled"):
        prepare.stage(
            tmp_path / "cache", weights_roots=["https://huggingface.co/model"]
        )


@pytest.mark.parametrize("mutation", ["modify", "add", "remove"])
def test_source_tampering_rejected(tmp_path, mutation):
    source = tmp_path / "vendor"
    shutil.copytree(prepare.VENDOR_ROOT, source)
    file = source / "src/depth_anything_3/cfg.py"
    if mutation == "modify":
        file.write_bytes(file.read_bytes() + b"\n# changed\n")
    elif mutation == "remove":
        file.unlink()
    else:
        (file.parent / "unexpected.py").write_text("pass\n")
    with pytest.raises(ValueError, match="source|inventory"):
        prepare.verify_source(source)


def test_staged_source_cannot_be_forged_by_editing_receipt(tmp_path, weights):
    local = tmp_path / "cache"
    prepare.stage(local, weights=str(weights), backend="local")
    path = local / "source/src/depth_anything_3/cfg.py"
    path.write_bytes(path.read_bytes() + b"\n# forged\n")
    receipt_path = local / "da3_bundle.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["files"][path.relative_to(local).as_posix()] = da3_assets.file_sha256(path)
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="pinned official source"):
        da3_assets.verify_bundle(local)


def test_preparation_imports_no_torch_or_public_hub():
    code = f"import sys; sys.path.insert(0, {str(PROJECT / 'scripts')!r}); import prepare_da3; "
    code += "assert 'torch' not in sys.modules; assert 'huggingface_hub' not in sys.modules; print('cpu-only')"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert "cpu-only" in result.stdout


def test_cli_has_no_download_flag():
    result = subprocess.run(
        [sys.executable, str(PROJECT / "scripts/prepare_da3.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--weights-root" in result.stdout
    assert "--download" not in result.stdout
