"""Check extension parity against the pinned upstream operators, with small tensors."""

import unittest
import torch
from torch import nn
from fvtr.models import vendor  # noqa: F401 - registers pinned Omega import path
from vggt_omega.models.aggregator import Aggregator
from vggt_omega.models.heads import DenseHead
from fvtr.models.backend import TokenAggregator


class OmegaInterfaceTest(unittest.TestCase):
    def test_external_grid_head_matches_native_and_backpropagates(self):
        torch.manual_seed(1)
        head = DenseHead(dim_in=32, features=8, out_channels=[8, 8, 8, 8])
        features = [None] * 24
        for i in (4, 11, 17, 23):
            features[i] = torch.randn(1, 2, 17 + 4 * 6, 32, requires_grad=True)
        images = torch.zeros(1, 2, 3, 64, 96)
        a = head(features, images, 17)
        b = head(features, torch.zeros(1, 2, 3, 256, 384), 17, grid_hw=(4, 6))
        torch.testing.assert_close(a[0], b[0], rtol=0, atol=0)
        torch.testing.assert_close(a[1], b[1], rtol=0, atol=0)
        b[0].mean().backward()
        self.assertGreater(features[4].grad.abs().sum().item(), 0)
        self.assertEqual(tuple(b[0].shape), (1, 2, 64, 96, 1))

    def test_frame_interframe_sequence_parity(self):
        # Keep the actual 1024-wide path but reduce depth only in this test.
        patches = torch.randn(1, 2, 4, 1024)

        class ConstantPatch(nn.Module):
            def forward(self, images):
                return patches.reshape(2, 4, 1024)

        base = Aggregator(
            depth=2,
            cached_layer_indices=(0, 1),
            register_attention_block_indices=[1],
            patch_embed=ConstantPatch(),
        )
        base.eval()
        # Bind the new forward to the same actual pretrained-compatible modules.
        with torch.no_grad():
            expected, start = base(torch.zeros(1, 2, 3, 32, 32))
            actual, new_start = TokenAggregator.forward(base, patches, (2, 2))
        self.assertEqual(start, new_start)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
