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
        self.load_report = dict(
            loaded_tensors=len(retained),
            omitted_classification_tensors=len(mapped) - len(retained),
        )

    def forward(self, images):
        if (
            getattr(self, "checkpoint_activations", False)
            and self.training
            and torch.is_grad_enabled()
        ):
            if any(
                m.training
                for m in self.modules()
                if isinstance(m, nn.modules.batchnorm._BatchNorm)
            ):
                raise ValueError("Encoder recomputation requires frozen BN statistics")
            # Non-reentrant checkpointing supports nested outputs and image inputs
            # without requires_grad. RNG preservation also covers stochastic depth.
            return checkpoint(self._forward, images, use_reentrant=False)
        return self._forward(images)

    def _forward(self, images):
        if images.ndim != 5:
            raise ValueError("Expected B,V,3,H,W")
        b, v, c, h, w = images.shape
        if c != 3 or h % 64 or w % 64:
            raise ValueError("FastViTHD baseline requires H,W divisible by 64")
        x = self.body.forward_embeddings(images.reshape(b * v, c, h, w))
        maps = {}
        for i, block in enumerate(self.body.network):
            x = block(x)
            if i in (4, 7, 10):
                maps[{4: "s2", 7: "s3", 10: "s4"}[i]] = x
        gh, gw = x.shape[-2:]
        if (gh, gw) != (h // 64, w // 64):
            raise ValueError("Unexpected official encoder grid")
        return dict(
            tokens=x.flatten(2).transpose(1, 2).reshape(b, v, gh * gw, self.channels),
            grid_hw=(gh, gw),
            features=maps,
        )
