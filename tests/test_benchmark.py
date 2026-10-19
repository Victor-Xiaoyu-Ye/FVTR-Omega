"""Timing isolation, geometry equivalence, and failure behavior without an NPU."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from fvtr.benchmark import _points_fp32, benchmark_model


class Runtime:
    device = torch.device("cpu")

    def __init__(self):
        self.syncs = 0

    def sync(self):
        self.syncs += 1


class GeometryModel(nn.Module):
    def __init__(self, fail_at=None):
        super().__init__()
        self.child = nn.Dropout()
        self.calls = []
        self.fail_at = fail_at

    def forward(self, images):
        self.calls.append(
            (self.training, self.child.training, torch.is_inference_mode_enabled())
        )
        b, v, _, h, w = images.shape
        depth = torch.full((b, v, h, w), 2.0, device=images.device)
        if len(self.calls) == self.fail_at:
            depth.fill_(math.nan)
        extrinsics = torch.eye(4, device=images.device).expand(b, v, 4, 4).clone()
        extrinsics[..., 0, 3] = 1.0
        intrinsics = torch.eye(3, device=images.device).expand(b, v, 3, 3).clone()
        return {"depth": depth, "extrinsics": extrinsics, "intrinsics": intrinsics}


class Memory:
    def __init__(self):
        self.resets = 0

    def reset_peak_memory_stats(self, device):
        self.resets += 1

    def memory_allocated(self, device):
        return 100

    def memory_reserved(self, device):
        return 200

    def max_memory_allocated(self, device):
        return 100 + 10 * self.resets

    def max_memory_reserved(self, device):
        return 200 + 20 * self.resets


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.images = torch.full((1, 2, 3, 2, 3), 0.5)
        self.runtime = Runtime()

    def run_model(self, model=None, **kwargs):
        # Cold=2, then measured durations=1,3,2. Warmup does not read clock.
        times = iter((0.0, 2.0, 10.0, 11.0, 20.0, 23.0, 30.0, 32.0))
        return benchmark_model(
            model or GeometryModel(),
            self.images,
            self.runtime,
            precision="fp32",
            warmup=2,
            iterations=3,
            clock=lambda: next(times),
            **kwargs,
        )

    def test_cold_warm_statistics_and_per_device_throughput(self):
        model = GeometryModel()
        result = self.run_model(model)
        self.assertEqual(result["cold_first_forward_seconds"], 2.0)
        self.assertEqual(result["warm_seconds"]["samples"], [1.0, 3.0, 2.0])
        self.assertEqual(result["warm_seconds"]["mean"], 2.0)
        self.assertEqual(result["warm_seconds"]["p50"], 2.0)
        self.assertAlmostEqual(result["warm_seconds"]["p90"], 2.8)
        self.assertEqual(result["scenes_per_second"], 0.5)
        self.assertEqual(result["images_per_second"], 1.0)
        self.assertEqual(len(model.calls), 6)
        self.assertGreaterEqual(self.runtime.syncs, 10)
        self.assertFalse(result["memory"]["available"])
        self.assertIsNone(result["memory"]["peak_allocated_bytes"])
        self.assertIn("quality_metrics", result["scope"]["excludes"])
        self.assertFalse(result["scope"]["training_DI_throughput"])
        self.assertNotIn("depth_absrel", result)

    def test_modes_and_inference_mode_are_restored(self):
        model = GeometryModel()
        model.train()
        model.child.eval()
        self.run_model(model)
        self.assertTrue(model.training)
        self.assertFalse(model.child.training)
        self.assertTrue(all(call == (False, False, True) for call in model.calls))
        self.assertFalse(torch.is_inference_mode_enabled())

    def test_memory_excludes_untimed_checks_and_records_baseline(self):
        memory = Memory()
        result = self.run_model(memory_api=memory)
        self.assertEqual(memory.resets, 3)
        self.assertEqual(result["memory"]["baseline_allocated_bytes"], 100)
        self.assertEqual(result["memory"]["peak_allocated_bytes"], 130)
        self.assertEqual(result["memory"]["peak_above_baseline_allocated_bytes"], 30)
        self.assertEqual(result["memory"]["peak_reserved_bytes"], 260)
        self.assertEqual(result["memory"]["peak_above_baseline_reserved_bytes"], 60)

    def test_points_are_full_resolution_fp32_in_camera_world_convention(self):
        captured = []

        def points(output):
            value = _points_fp32(output)
            captured.append(value.clone())
            return value

        with patch("fvtr.benchmark._points_fp32", side_effect=points):
            result = self.run_model(output_tasks="depth_camera_points")
        self.assertEqual(len(captured), 6)
        expected = torch.tensor(
            [
                [[-1.0, 0.0, 2.0], [1.0, 0.0, 2.0], [3.0, 0.0, 2.0]],
                [[-1.0, 2.0, 2.0], [1.0, 2.0, 2.0], [3.0, 2.0, 2.0]],
            ]
        )
        self.assertEqual(captured[0].shape, (1, 2, 2, 3, 3))
        self.assertEqual(captured[0].dtype, torch.float32)
        torch.testing.assert_close(captured[0][0, 0], expected)
        self.assertIn("full_resolution_FP32_unprojection", result["scope"]["includes"])
        self.assertEqual(
            result["scope"]["points"], "all_pixels_no_GT_mask_no_subsampling"
        )

    def test_points_fp32_disables_outer_autocast_and_handles_rotation(self):
        output = GeometryModel()(self.images)
        output["depth"] = output["depth"].bfloat16()
        output["intrinsics"] = output["intrinsics"].bfloat16()
        output["extrinsics"] = output["extrinsics"].bfloat16()
        output["extrinsics"][..., :3, :3] = torch.tensor(
            [[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=torch.bfloat16
        )
        with torch.autocast("cpu", dtype=torch.bfloat16):
            points = _points_fp32(output)
        self.assertEqual(points.dtype, torch.float32)
        torch.testing.assert_close(points[0, 0, 1, 2], torch.tensor([2.0, -3.0, 2.0]))

    def test_nan_in_any_phase_fails_and_restores_modes(self):
        for fail_at in (1, 2, 4, 6):
            model = GeometryModel(fail_at=fail_at)
            model.child.eval()
            with self.assertRaisesRegex(FloatingPointError, "Nonfinite"):
                self.run_model(model)
            self.assertTrue(model.training)
            self.assertFalse(model.child.training)

    def test_invalid_shapes_fail_instead_of_silently_resizing(self):
        model = GeometryModel()
        model.register_forward_hook(
            lambda _module, _args, output: {**output, "depth": output["depth"][..., :1]}
        )
        with self.assertRaisesRegex(ValueError, "Invalid benchmark output depth"):
            self.run_model(model)

    def test_validation_is_outside_clock_interval(self):
        events = []
        from fvtr.benchmark import _validate_output

        def clock():
            events.append("clock")
            return float(len(events))

        def validate(output, images):
            events.append("validate")
            _validate_output(output, images)

        with patch("fvtr.benchmark._validate_output", side_effect=validate):
            benchmark_model(
                GeometryModel(),
                self.images,
                self.runtime,
                precision="fp32",
                warmup=1,
                iterations=1,
                clock=clock,
            )
        self.assertEqual(
            events,
            ["clock", "clock", "validate", "validate", "clock", "clock", "validate"],
        )

    def test_invalid_protocol_and_clock_rejected(self):
        for options in (
            {"precision": "fp16"},
            {"warmup": 0},
            {"iterations": 0},
            {"iterations": True},
            {"output_tasks": "depth_only"},
        ):
            with self.assertRaises(ValueError):
                benchmark_model(GeometryModel(), self.images, self.runtime, **options)
        with self.assertRaisesRegex(ValueError, "duration"):
            benchmark_model(
                GeometryModel(),
                self.images,
                self.runtime,
                precision="fp32",
                warmup=1,
                iterations=1,
                clock=lambda: math.nan,
            )

    def test_no_silent_allocator_fallback(self):
        with self.assertRaisesRegex(RuntimeError, "statistics unavailable"):
            self.run_model(memory_api=SimpleNamespace())

    def test_bf16_selects_autocast_and_records_storage_dtype(self):
        model = GeometryModel()
        model.linear = nn.Linear(2, 2)
        observed = []

        def capture(_module, _args):
            observed.append(model.linear(torch.ones(2, 2)).dtype)

        model.register_forward_pre_hook(capture)
        times = iter((0.0, 1.0, 2.0, 3.0))
        result = benchmark_model(
            model,
            self.images,
            self.runtime,
            precision="bf16",
            warmup=1,
            iterations=1,
            clock=lambda: next(times),
        )
        self.assertEqual(observed, [torch.bfloat16] * 3)
        self.assertEqual(result["model_parameter_dtypes"], ["torch.float32"])
        model.bfloat16()
        with self.assertRaisesRegex(ValueError, "FP32 model parameters"):
            self.run_model(model)

    def test_input_dtype_cannot_silently_change_precision(self):
        self.images = self.images.bfloat16()
        with self.assertRaisesRegex(ValueError, "FP32 resident RGB"):
            self.run_model()

    def test_actual_patch_native_and_prefix_tokens_are_distinguished(self):
        model = GeometryModel()
        model.backend = SimpleNamespace(
            aggregator=SimpleNamespace(patch_token_start=17)
        )
        model.register_forward_hook(
            lambda _model, _args, output: {
                **output,
                "patch_tokens_per_view": 28,
                "native_encoder_patch_tokens_per_view": 448,
            }
        )
        result = self.run_model(model)
        self.assertEqual(result["patch_tokens_per_view"], 28)
        self.assertEqual(result["native_encoder_patch_tokens_per_view"], 448)
        self.assertEqual(result["prefix_tokens_per_view"], 17)
        self.assertEqual(result["total_tokens_per_view"], 45)

    def test_original_omega_token_prefix_and_native_fallback(self):
        model = GeometryModel()
        model.aggregator = SimpleNamespace(patch_token_start=17)
        model.register_forward_hook(
            lambda _model, _args, output: {**output, "patch_tokens_per_view": 448}
        )
        result = self.run_model(model)
        self.assertEqual(result["native_encoder_patch_tokens_per_view"], 448)
        self.assertEqual(result["total_tokens_per_view"], 465)
        unknown = self.run_model()
        self.assertIsNone(unknown["patch_tokens_per_view"])
        self.assertIsNone(unknown["prefix_tokens_per_view"])
        self.assertIsNone(unknown["total_tokens_per_view"])

    def test_invalid_input_and_focal_lengths_rejected(self):
        self.images[0, 0, 0, 0, 0] = 1.1
        with self.assertRaisesRegex(ValueError, "RGB"):
            self.run_model()
        self.images.fill_(0.5)
        model = GeometryModel()

        def invalid_focal(_model, _args, output):
            output["intrinsics"][..., 0, 0] = 0
            return output

        model.register_forward_hook(invalid_focal)
        with self.assertRaisesRegex(ValueError, "focal"):
            self.run_model(model)


if __name__ == "__main__":
    unittest.main()
