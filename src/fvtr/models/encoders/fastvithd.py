import torch
from safetensors.torch import load_file
from torch import nn
from torch.utils.checkpoint import checkpoint

from fvtr.models.vendor import apple_module


class FastViTHDEncoder(nn.Module):
    """Official S4 features before the classification expansion, stride 64, C=1536.

    The official deployed convolutions remain differentiable. RGB is in [0,1],
    matching Apple's MobileCLIP image processor. No ADS architecture is used.
    """

    stride = 64
    channels = 1536

    def __init__(self, checkpoint):
        super().__init__()
        self.body = apple_module().fastvithd()
        self.body.conv_exp = nn.Identity()
        self.body.head = nn.Identity()
        state = load_file(str(checkpoint), device="cpu")
        prefix = "model.vision_tower.vision_tower.model."
        mapped = {
            k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)
        }
        if not mapped:
            raise ValueError("Expected extracted official FastVLM vision_tower state")
        retained = {
            k: v for k, v in mapped.items() if not k.startswith(("conv_exp.", "head."))
        }
        self.body.load_state_dict(retained, strict=True)
        self.load_report = {
            "loaded_tensors": len(retained),
            "omitted_classification_tensors": len(mapped) - len(retained),
        }

    def forward(self, images):
        recompute = (
            getattr(self, "checkpoint_activations", False)
            and self.training
            and torch.is_grad_enabled()
        )
        if recompute and any(
            m.training
            for m in self.modules()
            if isinstance(m, nn.modules.batchnorm._BatchNorm)
        ):
            raise ValueError("Encoder recomputation requires frozen BN statistics")
        return self._forward(images, recompute=recompute)

    def _forward(self, images, recompute=False):
        if images.ndim != 5:
            raise ValueError("Expected B,V,3,H,W")
        b, v, c, h, w = images.shape
        if c != 3 or h % 64 or w % 64:
            raise ValueError("FastViTHD baseline requires H,W divisible by 64")
        x = images.reshape(b * v, c, h, w)
        x = self._run_layer(self.body.forward_embeddings, x, recompute)
        maps = {}
        for i, block in enumerate(self.body.network):
            if recompute and isinstance(block, nn.Sequential):
                # A stage contains up to 24 residual blocks. One checkpoint around
                # the entire encoder would recreate their saved activations
                # together during backward. Recompute one complete block at a
                # time, preserving its internal residual path and module keys.
                for layer in block:
                    x = self._run_layer(layer, x, recompute=True)
            else:
                x = self._run_layer(block, x, recompute)
            if i in (4, 7, 10) or (i == 2 and getattr(self, "return_s1", False)):
                maps[{2: "s1", 4: "s2", 7: "s3", 10: "s4"}[i]] = x
        gh, gw = x.shape[-2:]
        if (gh, gw) != (h // 64, w // 64):
            raise ValueError("Unexpected official encoder grid")
        return {
            "tokens": x.flatten(2)
            .transpose(1, 2)
            .reshape(b, v, gh * gw, self.channels),
            "grid_hw": (gh, gw),
            "features": maps,
        }

    @staticmethod
    def _run_layer(layer, x, recompute):
        if recompute:
            # Non-reentrant mode supports image inputs without requires_grad.
            # Keep RNG state for dropout/stochastic depth and frozen BN buffers.
            return checkpoint(layer, x, use_reentrant=False, preserve_rng_state=True)
        return layer(x)
