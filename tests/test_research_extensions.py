import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from fvtr.models import vendor  # noqa: F401
from vggt_omega.models.layers import SelfAttentionBlock
from fvtr.models.extensions.memory import (
    HighResMemory,
    HighResRefinement,
    MemoryDepthQueries,
    sample_depth_queries,
)
from fvtr.models.extensions.cache import InferenceCache
from fvtr.models.extensions.routing import camera_roles, route_block, metadata_for
from fvtr.models.hybrid import FastViTHDOmega
from fvtr.models.research import ResearchFastViTHDOmega
from fvtr.parallel.layout import SceneLayout, SceneBatches, plan_for_rank, select_size
from fvtr.configuration import load_config


class ScenePlanTest(unittest.TestCase):
    def test_scene_groups_have_one_reference_and_exact_coverage(self):
        for size in (2, 4, 8):
            for layout in (SceneLayout(16), SceneLayout(3, 8, "camera")):
                groups = {}
                for rank in range(8):
                    plan = plan_for_rank(layout, 8, rank, size)
                    groups.setdefault(plan.ranks, []).extend(plan.indices)
                    if 0 in plan.indices:
                        self.assertEqual(rank, plan.reference_owner)
                    role = camera_roles(
                        torch.tensor([[[[7.0]], [[3.0]]]]), torch.tensor([plan.indices])
                    )
                    self.assertEqual(
                        int((role == 7).sum()), int(rank == plan.reference_owner)
                    )
                for ranks, indices in groups.items():
                    self.assertEqual(sorted(indices), list(range(layout.frames)))
                    self.assertEqual(indices.count(0), 1)
                    self.assertEqual(ranks[0] % size, 0)
        self.assertEqual(plan_for_rank(SceneLayout(8), 8, 4, 4).reference_owner, 4)
        self.assertEqual(
            plan_for_rank(SceneLayout(3, 8, "camera"), 8, 3, 8).indices, (3, 11, 19)
        )

    def test_dynamic_resume_and_independent_scene_ids(self):
        kwargs = dict(
            total=30,
            batch=2,
            rank=4,
            world=8,
            layout=SceneLayout(16),
            allowed=(1, 2, 4, 8),
            mode="random",
            seed=99,
        )
        full = list(SceneBatches(start=0, **kwargs))
        self.assertEqual(full[17:], list(SceneBatches(start=17, **kwargs)))
        for units, expected in ((1, 1), (3, 1), (6, 2), (8, 8), (12, 4)):
            self.assertEqual(select_size(SceneLayout(units), 8), expected)
        ids = []
        for rank in range(8):
            requests = next(
                iter(SceneBatches(0, 1, 1, rank, 8, SceneLayout(8), (4,), "fixed"))
            )
            ids.append(requests[0].sample_index)
        self.assertEqual(ids, [0, 0, 0, 0, 1, 1, 1, 1])
        with self.assertRaises(ValueError):
            plan_for_rank(SceneLayout(3), 8, 0, 8)


class MemoryTest(unittest.TestCase):
    def test_memory_refinement_and_query_gradients(self):
        torch.manual_seed(4)
        features = {
            "s2": torch.randn(2, 384, 4, 8, requires_grad=True),
            "s3": torch.randn(2, 768, 2, 4, requires_grad=True),
        }
        module = HighResMemory(32, (2, 3), layers=1)
        memory, projected = module(features, 1, 2)
        self.assertEqual(memory.shape, (1, 2, 5, 32))
        self.assertEqual(projected.shape, (1, 2, 5, 1024))
        refinement = HighResRefinement(32, channels=16)
        depth = torch.ones(1, 2, 64, 128)
        refined = refinement(depth, features, memory)
        torch.testing.assert_close(refined, depth, rtol=0, atol=0)
        decoder = MemoryDepthQueries(32)
        uv = torch.rand(2, 9, 2)
        a = decoder(
            memory.flatten(0, 1), uv, torch.tensor([0, 1]), torch.zeros(2), chunk_size=3
        )
        b = decoder(
            memory.flatten(0, 1), uv, torch.tensor([0, 1]), torch.zeros(2), chunk_size=9
        )
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
        (refined.mean() + projected.square().mean() + a.square().mean()).backward()
        for feature in features.values():
            self.assertTrue(torch.isfinite(feature.grad).all())
            self.assertGreater(feature.grad.abs().sum(), 0)
        self.assertGreater(refinement.refine[2].weight.grad.abs().sum(), 0)

    def test_hard_sampling_masks_padding_and_no_valid_pixels(self):
        depth = torch.ones(1, 2, 4, 6)
        depth[..., 3:] = 5
        valid = torch.ones_like(depth, dtype=torch.bool)
        valid[:, 1] = False
        depth[:, 1] = float("nan")
        a = sample_depth_queries(depth, valid, (4, 6), queries=30, hard_ratio=0.5)
        b = sample_depth_queries(depth, valid, (4, 6), queries=30, hard_ratio=0.5)
        self.assertTrue(torch.equal(a["indices"], b["indices"]))
        self.assertEqual(a["valid"][0].sum(), 24)
        self.assertEqual(a["valid"][1].sum(), 0)
        self.assertTrue(torch.isfinite(a["target"]).all())
        self.assertTrue(all(i % 6 in (2, 3) for i in a["indices"][0, :8].tolist()))
        self.assertEqual(len(set(a["indices"][0, :24].tolist())), 24)


class CacheAndRoutingTest(unittest.TestCase):
    def test_metadata_rejects_missing_reference_ragged_grid_and_float_ids(self):
        images = torch.zeros(1, 3, 3, 16, 16)
        metadata = dict(
            sequence_indices=torch.tensor([[0, 1, 2]]),
            time_ids=torch.tensor([[0, 0, 1]]),
            camera_ids=torch.tensor([[0, 1, 0]]),
        )
        with self.assertRaisesRegex(ValueError, "rectangular"):
            metadata_for(images, metadata)
        metadata["time_ids"] = torch.tensor([[0, 1, 2]])
        metadata["camera_ids"] = torch.tensor([[0, 0, 0]])
        metadata["sequence_indices"] = torch.tensor([[1, 2, 3]])
        with self.assertRaisesRegex(ValueError, "reference"):
            metadata_for(images, metadata)
        metadata["sequence_indices"] = torch.tensor([[0.0, 1.0, 2.0]])
        with self.assertRaisesRegex(ValueError, "integer"):
            metadata_for(images, metadata)

    def test_unfrozen_encoder_keeps_bn_stats_fixed_with_trainable_affine(self):
        def small_base(model, config):
            torch.nn.Module.__init__(model)
            model.encoder = torch.nn.Sequential(torch.nn.BatchNorm2d(3))
            model.backend = torch.nn.Linear(3, 3)
            model.freeze_encoder = model.freeze_backend = False

        with patch.object(FastViTHDOmega, "__init__", small_base):
            model = ResearchFastViTHDOmega(dict(extensions=dict(enabled=True)))
        model.eval().train()
        before = model.encoder[0].running_mean.clone()
        model.encoder(torch.randn(2, 3, 4, 4) + 5).square().mean().backward()
        torch.testing.assert_close(
            model.encoder[0].running_mean, before, rtol=0, atol=0
        )
        self.assertFalse(model.encoder[0].training)
        self.assertTrue(model.encoder[0].weight.requires_grad)
        self.assertGreater(model.encoder[0].weight.grad.abs().sum(), 0)

    def test_cache_bounds_and_context_invalidation(self):
        cache = InferenceCache(max_entries=2, max_bytes=32)
        cache.bind(("scene-a", "ref-0", "model-version-1"))
        x = torch.ones(4, requires_grad=True)
        cache.put("a", {"x": x})
        self.assertFalse(cache.get("a")["x"].requires_grad)
        cache.put("b", {"x": x})
        cache.put("c", {"x": x})
        self.assertIsNone(cache.get("a"))
        self.assertEqual(cache.bytes, 32)
        cache.bind(("scene-a", "ref-1", "model-version-1"))
        self.assertEqual(cache.bytes, 0)
        cache.put("too-large", {"x": torch.zeros(9)})
        self.assertEqual(len(cache.entries), 0)

    def test_axis_attention_and_scene_tail_have_correct_dependencies(self):
        torch.manual_seed(5)
        block = SelfAttentionBlock(32, 4, qkv_bias=True).eval()
        x = torch.randn(1, 4, 21, 32)
        metadata = dict(
            time_ids=torch.tensor([[0, 0, 1, 1]]),
            camera_ids=torch.tensor([[0, 1, 0, 1]]),
        )
        reference = route_block(block, x, "cross_view", 19, metadata)
        changed = x.clone()
        changed[:, 2:] += torch.randn_like(changed[:, 2:])
        actual = route_block(block, changed, "cross_view", 19, metadata)
        torch.testing.assert_close(reference[:, :2], actual[:, :2], rtol=0, atol=0)
        temporal = route_block(block, x, "temporal", 19, metadata)
        self.assertFalse(
            torch.equal(
                temporal[:, :2],
                route_block(block, changed, "temporal", 19, metadata)[:, :2],
            )
        )
        scene = route_block(block, x, "scene", 19, metadata, scene_count=2)
        torch.testing.assert_close(scene[:, :, 19:], x[:, :, 19:], rtol=0, atol=0)
        self.assertFalse(torch.equal(scene[:, :, 17:19], x[:, :, 17:19]))

    def test_dormant_config_preserves_baseline_and_cycle_rejected(self):
        repo = Path(__file__).resolve().parents[1]
        env = {
            "FVTR_DEPS": "/tmp/deps",
            "FVTR_RUN_DIR": "/tmp/run",
            "FVTR_CURRENT_OUTPUT": "/tmp/primary",
            "FVTR_MIRROR_OUTPUT": "/tmp/mirror",
        }
        with patch.dict("os.environ", env):
            baseline = load_config(repo / "configs/dl3dv_baseline.yaml")
            cfg = load_config(repo / "configs/experiments/dormant.yaml")
        self.assertFalse(cfg["model"]["extensions"]["enabled"])
        self.assertFalse(cfg["runtime"]["scene_parallel"]["enabled"])
        stripped = copy.deepcopy(cfg)
        del stripped["model"]["extensions"]
        del stripped["runtime"]["scene_parallel"]
        self.assertEqual(stripped, baseline)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cycle.yaml"
            path.write_text("extends: cycle.yaml")
            with self.assertRaises(ValueError):
                load_config(path)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
