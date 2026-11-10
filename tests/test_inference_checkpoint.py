"""Inference stages one pinned own-run state and restores model tensors only."""

import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from fvtr.io.artifacts import atomic_json, sha256
from fvtr.io.inference_checkpoint import (
    load_inference_weights,
    prepare_inference_checkpoint,
)
from fvtr.io.storage import Storage

ROOT = Path(__file__).resolve().parents[1]


class InferenceCheckpointTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="fvtr-inference-test-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.storage = Storage("local", retries=1)
        self.config = {
            "name": "test_geometry_model",
            "joint_finetune": {"encoder_norm": "frozen_stats"},
            "encoder_checkpoint": "/base/encoder.pt",
            "omega_checkpoint": "/base/omega.pt",
        }
        self.base_hashes = {"encoder_sha256": "1" * 64, "omega_sha256": "2" * 64}
        self.contract = {
            "model": {
                key: value
                for key, value in self.config.items()
                if not key.endswith("_checkpoint")
            },
            "train": {"seed": 3407, "steps": 6000},
            "manifest_sha256": "3" * 64,
            **self.base_hashes,
        }
        self.source = torch.nn.Linear(2, 1)
        with torch.no_grad():
            self.source.weight.fill_(7)
            self.source.bias.fill_(9)

    def state(self, contract=None):
        contract = copy.deepcopy(contract or self.contract)
        digest = hashlib.sha256(
            json.dumps(contract, sort_keys=True).encode()
        ).hexdigest()
        return {
            "model": copy.deepcopy(self.source.state_dict()),
            "optimizer": {"state": {"do_not_restore": 123}, "param_groups": []},
            "scheduler": {"last_epoch": 20},
            "rng": {"do_not_restore": 456},
            "step": 20,
            "contract": contract,
            "contract_sha256": digest,
            "source_tree": {"sha256": "4" * 64},
        }

    def write_run(self, name="primary", state=None, pointer_changes=None):
        root = self.root / name
        path = root / "checkpoints/step_00000020_inference.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        state = self.state() if state is None else state
        torch.save(state, path)
        pointer = {
            "schema": "fvtr-checkpoint-v1",
            "step": state["step"],
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
            "path": path.relative_to(root).as_posix(),
            "contract_sha256": state["contract_sha256"],
        }
        pointer.update(pointer_changes or {})
        atomic_json(root / "best.json", pointer)
        return root, path, pointer

    def prepare(self, roots, expected=None):
        return prepare_inference_checkpoint(
            self.storage,
            [str(root) for root in roots],
            "best",
            self.root / "cache",
            expected,
        )

    def test_same_sha_mirror_fallback_does_not_follow_its_other_alias(self):
        primary, primary_path, pointer = self.write_run()
        mirror, _, _ = self.write_run("mirror", self.state(), {"step": 19})
        mirror_path = mirror / pointer["path"]
        shutil.copyfile(primary_path, mirror_path)
        primary_path.write_bytes(b"corrupted primary object")
        with patch.object(self.storage, "copy", wraps=self.storage.copy) as copier:
            receipt = self.prepare([primary, primary, mirror], pointer["sha256"])
        self.assertEqual(receipt["roots"], [str(primary), str(mirror)])
        self.assertEqual(receipt["pointer"], pointer)
        self.assertEqual(sha256(receipt["path"]), pointer["sha256"])
        self.assertEqual(
            [Path(call.args[0]) for call in copier.call_args_list],
            [primary_path, mirror_path],
        )

    def test_requested_sha_skips_wrong_pointer_and_rejects_all_wrong_pointers(self):
        primary, _, _ = self.write_run()
        other = self.state()
        other["model"]["bias"].fill_(15)
        mirror, _, wanted = self.write_run("mirror", other)
        receipt = self.prepare([primary, mirror], wanted["sha256"])
        self.assertEqual(receipt["pointer"], wanted)
        with patch.object(self.storage, "copy") as copier:
            with self.assertRaisesRegex(IOError, "requested SHA256"):
                self.prepare([primary, mirror], "0" * 64)
            copier.assert_not_called()

    def test_cache_is_sha_checked_and_reused_then_repaired_when_corrupt(self):
        root, _, pointer = self.write_run()
        receipt = self.prepare([root])
        with patch.object(self.storage, "copy", wraps=self.storage.copy) as copier:
            self.assertEqual(self.prepare([root]), receipt)
            copier.assert_not_called()
            cache = Path(receipt["path"])
            content = bytearray(cache.read_bytes())
            content[-1] ^= 1
            cache.write_bytes(content)
            self.prepare([root])
            self.assertEqual(copier.call_count, 1)
        self.assertEqual(sha256(receipt["path"]), pointer["sha256"])

    def test_corrupt_payloads_and_wrong_byte_count_are_rejected(self):
        root, path, pointer = self.write_run()
        path.write_bytes(b"wrong checkpoint contents")
        with self.assertRaisesRegex(IOError, "No valid artifact candidate"):
            self.prepare([root])
        self.assertFalse(list((self.root / "cache").glob("*.partial.*")))
        root, _, pointer = self.write_run("size_mismatch", pointer_changes={"bytes": 1})
        with self.assertRaisesRegex(ValueError, "byte count"):
            self.prepare([root], pointer["sha256"])

    def test_local_torch_checkpoint_loads_only_model_strictly(self):
        root, _, pointer = self.write_run()
        receipt = self.prepare([root])
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.03)
        before_optimizer = copy.deepcopy(optimizer.state_dict())
        rng = torch.get_rng_state().clone()
        relocated = dict(self.config, encoder_checkpoint="/cache/new/encoder.pt")
        with patch.object(
            torch.optim.Optimizer,
            "load_state_dict",
            side_effect=AssertionError("optimizer"),
        ):
            result = load_inference_weights(model, relocated, receipt, self.base_hashes)
        for name, tensor in model.state_dict().items():
            torch.testing.assert_close(
                tensor, self.source.state_dict()[name], rtol=0, atol=0
            )
        self.assertEqual(optimizer.state_dict(), before_optimizer)
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        self.assertEqual(result["step"], 20)
        self.assertEqual(result["sha256"], pointer["sha256"])
        self.assertEqual(result["training_config"], self.contract["train"])
        self.assertEqual(
            result["training_manifest_sha256"], self.contract["manifest_sha256"]
        )

    def test_modified_local_content_rejected_before_deserialization(self):
        root, _, _ = self.write_run()
        receipt = self.prepare([root])
        path = Path(receipt["path"])
        payload = bytearray(path.read_bytes())
        payload[-1] ^= 1
        path.write_bytes(payload)
        with patch("fvtr.io.npu_checkpoint.load_trusted_cpu") as loader:
            with self.assertRaisesRegex(ValueError, "SHA256/size mismatch"):
                load_inference_weights(
                    self.source, self.config, receipt, self.base_hashes
                )
            loader.assert_not_called()

    def test_model_config_base_hash_and_identity_mismatches_are_rejected(self):
        for kind in (
            "config",
            "base_hash",
            "step",
            "contract",
            "state_digest",
            "pointer_digest",
        ):
            with self.subTest(kind=kind):
                state = self.state()
                config, hashes, pointer_changes = (
                    dict(self.config),
                    dict(self.base_hashes),
                    {},
                )
                if kind == "config":
                    config["joint_finetune"] = {"encoder_norm": "train"}
                elif kind == "base_hash":
                    hashes["omega_sha256"] = "0" * 64
                elif kind == "step":
                    pointer_changes["step"] = 19
                elif kind == "contract":
                    state["contract"]["train"]["seed"] = 7
                elif kind == "state_digest":
                    state["contract_sha256"] = "5" * 64
                elif kind == "pointer_digest":
                    pointer_changes["contract_sha256"] = "6" * 64
                root, _, _ = self.write_run(kind, state, pointer_changes)
                receipt = self.prepare([root])
                target = torch.nn.Linear(2, 1)
                with patch.object(target, "load_state_dict") as loader:
                    with self.assertRaises(ValueError):
                        load_inference_weights(target, config, receipt, hashes)
                    loader.assert_not_called()

    def test_strict_state_rejects_missing_extra_or_wrong_shape_parameters(self):
        for kind in ("missing", "extra", "shape"):
            with self.subTest(kind=kind):
                state = self.state()
                if kind == "missing":
                    del state["model"]["bias"]
                elif kind == "extra":
                    state["model"]["unrelated"] = torch.zeros(1)
                else:
                    state["model"]["weight"] = torch.zeros(1, 3)
                root, _, _ = self.write_run(kind, state)
                receipt = self.prepare([root])
                target = torch.nn.Linear(2, 1)
                # Validation now rejects the entire state before any partial load.
                with patch.object(target, "load_state_dict") as loader:
                    with self.assertRaises(ValueError):
                        load_inference_weights(
                            target, self.config, receipt, self.base_hashes
                        )
                    loader.assert_not_called()

    def test_cli_writes_receipt_and_wrong_sha_returns_nonzero_without_receipt(self):
        root, _, pointer = self.write_run()
        receipt = self.root / "cli/receipt.json"
        command = [
            sys.executable,
            str(ROOT / "scripts/prepare_inference_checkpoint.py"),
            "--root",
            str(root),
            "--pointer",
            "best",
            "--backend",
            "local",
            "--cache",
            str(self.root / "cli/cache"),
            "--receipt",
            str(receipt),
            "--expected-sha256",
            pointer["sha256"],
        ]
        result = subprocess.run(command, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(json.loads(receipt.read_text())["pointer"], pointer)
        self.assertIn("step=20", result.stdout)
        receipt.unlink()
        command[-1] = "0" * 64
        result = subprocess.run(command, capture_output=True, text=True, timeout=20)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(receipt.exists())


if __name__ == "__main__":
    unittest.main()
