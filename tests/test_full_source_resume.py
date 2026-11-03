import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from fvtr.io.artifacts import atomic_json
from fvtr.io.storage import Storage

spec = importlib.util.spec_from_file_location(
    "full_source_cli",
    Path(__file__).resolve().parents[1] / "scripts/prepare_full_model_source.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize(
    "schema", ["fvtr-training-v9", "fvtr-training-v10", "fvtr-training-v11"]
)
def test_cold_resume_needs_only_own_run_metadata(tmp_path, schema):
    pointer = dict(
        schema="fvtr-checkpoint-v1",
        path="checkpoints/source.pt",
        bytes=100,
        step=6000,
        sha256="a" * 64,
        contract_sha256="b" * 64,
    )
    contract = dict(
        schema=schema,
        initialization=dict(schema="fvtr-full-model-init-v1", source_pointer=pointer),
    )
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    run = tmp_path / "own-run"
    atomic_json(run / "run.json", dict(contract=contract, contract_sha256=digest))
    receipt = module.prepare(
        Storage("local", retries=1),
        [str(tmp_path / "unavailable-source")],
        [str(tmp_path / "new-output"), str(run)],
        tmp_path / "cache",
        "a" * 64,
        resume=True,
    )
    assert receipt["pointer"] == pointer
    assert not Path(receipt["path"]).exists()
    with pytest.raises(IOError, match="Cannot recover"):
        module.prepare(
            Storage("local", retries=1),
            [],
            [str(run)],
            tmp_path / "cache",
            "c" * 64,
            resume=True,
        )
    with pytest.raises(IOError, match="Cannot recover"):
        module.prepare(
            Storage("local", retries=1),
            [],
            [str(tmp_path / "absent")],
            tmp_path / "cache",
            "a" * 64,
            resume=True,
        )
