"""Exercise cached exports with torch_npu's strict mmap filename requirement."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load

from fvtr.io.artifacts import atomic_json, sha256


class AdapterExportTest(unittest.TestCase):
    def export_cached_checkpoint(self, cpu_npu):
        script = Path(__file__).resolve().parents[1] / "scripts/export_adapter.py"
        spec = importlib.util.spec_from_file_location("export_adapter", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        real_load = torch.load

        def strict_load(filename, **kwargs):
            if kwargs.get("mmap") and not isinstance(filename, str):
                raise TypeError(
                    "f must be a string filename in order to use mmap argument"
                )
            self.assertEqual(kwargs["map_location"], "cpu")
            self.assertTrue(kwargs["mmap"])
            self.assertFalse(kwargs["weights_only"])
            return real_load(filename, **kwargs)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            adapter = torch.nn.Sequential(
                torch.nn.LayerNorm(1536),
                torch.nn.Linear(1536, 1024),
                torch.nn.LayerNorm(1024),
            )
            checkpoint = root / "original.pt"
            torch.save(
                dict(
                    step=200,
                    contract_sha256="test-contract",
                    contract=dict(
                        model=dict(freeze_encoder=True, freeze_backend=True),
                        encoder_sha256="test-encoder",
                        omega_sha256="test-omega",
                    ),
                    model={f"adapter.{k}": v for k, v in adapter.state_dict().items()},
                ),
                checkpoint,
            )
            digest = sha256(checkpoint)
            checkpoint.rename(root / (digest + ".pt"))
            pointer = dict(
                schema="fvtr-checkpoint-v1",
                path="checkpoints/unused.pt",
                sha256=digest,
                step=200,
                contract_sha256="test-contract",
            )
            atomic_json(root / "best.json", pointer)
            args = [
                str(script),
                "--run-root",
                str(root),
                "--pointer",
                "best",
                "--expected-sha256",
                digest,
                "--cache",
                str(root),
                "--output",
                str(root / "export"),
                "--backend",
                "local",
            ]
            if cpu_npu:
                args.append("--cpu-npu-export")
            with (
                patch.object(sys, "argv", args),
                patch.object(torch, "load", side_effect=strict_load) as loader,
                patch.object(
                    module,
                    "stage_checked",
                    side_effect=AssertionError(
                        "Valid cached checkpoint must not be downloaded"
                    ),
                ),
            ):
                module.main()
            loader.assert_called_once()
            exported = load((root / "export/adapter.safetensors").read_bytes())
            torch.testing.assert_close(exported, adapter.state_dict(), rtol=0, atol=0)
            metadata = json.loads(
                (root / "export/adapter.json").read_text(encoding="utf-8")
            )
            self.assertEqual(metadata["source_pointer"], pointer)
            self.assertEqual(
                metadata["sha256"], sha256(root / "export/adapter.safetensors")
            )
            self.assertEqual(metadata["parameters"], 1579008)

    def test_cached_cpu_npu_export_uses_string_mmap_path(self):
        self.export_cached_checkpoint(cpu_npu=True)

    def test_cached_standard_export_uses_string_mmap_path(self):
        self.export_cached_checkpoint(cpu_npu=False)


if __name__ == "__main__":
    unittest.main()
