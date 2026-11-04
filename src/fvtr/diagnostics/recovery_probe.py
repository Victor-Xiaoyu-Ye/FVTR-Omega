"""Bounded interventions on the S2/S3 skip only; no parameter mutations."""

import hashlib
from contextlib import contextmanager

import torch

MODES = (
    "normal",
    "repeat",
    "skip_off",
    "zero_input",
    "spatial_shuffle",
    "bias_only",
    "feature_only",
)
INDICES = (0, 8, 16, 24, 32, 40)
MANIFEST_SHA = "bf1f6ef8cf74e46532a9661495202a784fcb76224786ed6ae1e71dde5247d668"
WINDOW_SHA = "7e4235abf5f91d045aa9ba2ee15eb518a71455d0f557f730990d906d7b9afca8"
CHECKPOINTS = {
    "late": "c5760cd3fec461e495394136d8fa342045356027f9bd1318c3f945c4172cb916",
    "pyramid": "f710dd7661ca8d5ac7aa903de79c84743712b9d3946128d54bc778b38de0d6f2",
}


def rms(value):
    return float(value.float().square().mean().sqrt())


def weight_audit(module):
    digest = hashlib.sha256()
    tensors = {}
    for name, value in module.state_dict().items():
        cpu = value.detach().float().cpu().contiguous()
        if not bool(torch.isfinite(cpu).all()):
            raise ValueError(f"Nonfinite skip tensor: {name}")
        digest.update(name.encode())
        digest.update(cpu.numpy().tobytes())
        tensors[name] = {
            "shape": list(value.shape),
            "rms": rms(cpu),
            "max_abs": float(cpu.abs().max()),
        }
    return {"sha256": digest.hexdigest(), "tensors": tensors}


@contextmanager
def intervention(module, mode, seed=3409, observations=None):
    if mode not in MODES or module.training or torch.is_grad_enabled():
        raise ValueError("Probe requires a supported mode and no_grad eval")
    handles = []
    try:
        for stage_index, (name, block) in enumerate(module.stages.items()):
            if mode in ("zero_input", "spatial_shuffle"):

                def change_input(layer, args, offset=stage_index):
                    value = args[0]
                    if mode == "zero_input":
                        return (torch.zeros_like(value),)
                    # A CPU generator avoids altering model/device RNG. The same
                    # spatial permutation is used across views and channels.
                    gen = torch.Generator(device="cpu").manual_seed(seed + offset)
                    perm = torch.randperm(
                        value.shape[-2] * value.shape[-1], generator=gen
                    ).to(value.device)
                    return (value.flatten(2).index_select(2, perm).reshape_as(value),)

                handles.append(block[0].register_forward_pre_hook(change_input))

            def change_output(layer, args, output, stage=name):
                bias = layer.bias.reshape(1, -1, 1, 1)
                if observations is not None:
                    spatial = output - output.mean((-2, -1), keepdim=True)
                    observations.setdefault(stage, []).append(
                        {
                            "residual_rms": rms(output),
                            "final_bias_rms": rms(bias),
                            "non_final_bias_term_rms": rms(output - bias),
                            "spatial_rms": rms(spatial),
                            "spatial_to_total_rms": rms(spatial)
                            / max(rms(output), 1e-12),
                        }
                    )
                if mode == "skip_off":
                    return torch.zeros_like(output)
                if mode == "bias_only":
                    return bias.expand_as(output)
                if mode == "feature_only":
                    # Removes only the last projection bias. Upstream biases
                    # remain; this is not a pure image-conditioned decomposition.
                    return output - bias
                return output

            handles.append(block[-1].register_forward_hook(change_output))
        yield
    finally:
        for handle in handles:
            handle.remove()


def depth_change(current, reference, target, threshold=0.05):
    valid = target["valid"]
    gt = target["depth"].float().clamp_min(1e-6).log()
    edges = torch.zeros_like(valid)
    for axis in (-1, -2):
        n = gt.shape[axis] - 1
        boundary = valid.narrow(axis, 0, n) & valid.narrow(axis, 1, n)
        boundary &= gt.diff(dim=axis).abs() >= threshold
        edges.narrow(axis, 0, n).logical_or_(boundary)
        edges.narrow(axis, 1, n).logical_or_(boundary)
    delta = (
        current.float().clamp_min(1e-6).log() - reference.float().clamp_min(1e-6).log()
    )

    def mean(value, mask):
        count = int(mask.to(torch.int32).sum())
        return float(value.masked_fill(~mask, 0).sum()) / count if count else None

    signed = mean(delta, valid)
    if signed is None:
        raise ValueError("No valid diagnostic depth")
    return {
        "mean_abs_log_change": mean(delta.abs(), valid),
        "edge_mean_abs_log_change": mean(delta.abs(), edges),
        "signed_log_change": signed,
        "centered_log_change_rms": mean((delta - signed).square(), valid) ** 0.5,
    }
