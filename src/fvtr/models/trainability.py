"""Explicit tuning policies without detaching frozen computation paths."""

from torch import nn


def configure_joint(model, policy):
    """Tune the entire geometry path with fixed pretrained normalization statistics."""
    if policy != {"encoder_norm": "frozen_stats"}:
        raise ValueError("Joint tuning requires encoder_norm=frozen_stats")
    if model.freeze_encoder or model.freeze_backend:
        raise ValueError(
            "Joint tuning requires freeze_encoder=false, freeze_backend=false"
        )
    if getattr(model, "partial_unfreeze", None) is not None:
        raise ValueError("Partial and joint tuning policies are mutually exclusive")
    model.requires_grad_(True)
    # No confidence loss is defined. Preserve the pretrained projection exactly.
    model.backend.dense_head.proj_conf.requires_grad_(False)
    model.backend.aggregator.checkpoint_trainable_blocks_only = True


def joint_train_mode(model, policy):
    if policy != {"encoder_norm": "frozen_stats"}:
        raise ValueError("Joint tuning requires encoder_norm=frozen_stats")
    # Statistics must not depend on variable scene length or per-rank image count.
    # Affine parameters retain gradients; eval mode does not detach the encoder.
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def partial_modules(model, policy):
    if set(policy) != {"aggregator_last_pairs", "camera_last_blocks"}:
        raise ValueError(
            "Partial tuning requires explicit aggregator/camera tail lengths"
        )
    aggregator = model.backend.aggregator
    camera = model.backend.camera_head
    modules = [
        model.adapter,
        camera.camera_branch,
        camera.token_norm,
        camera.trunk_norm,
    ]
    for key, stacks in (
        (
            "aggregator_last_pairs",
            (aggregator.frame_blocks, aggregator.inter_frame_blocks),
        ),
        ("camera_last_blocks", (camera.trunk,)),
    ):
        count = policy[key]
        if type(count) is not int or not 0 <= count <= min(map(len, stacks)):
            raise ValueError(f"Invalid partial tuning tail: {key}={count}")
        for stack in stacks:
            modules.extend(list(stack)[len(stack) - count :])
    return modules


def configure_partial(model, policy):
    if not model.freeze_encoder or model.freeze_backend:
        raise ValueError(
            "Partial tuning requires freeze_encoder=true, freeze_backend=false"
        )
    model.requires_grad_(False)
    for module in partial_modules(model, policy):
        module.requires_grad_(True)
    model.backend.aggregator.checkpoint_trainable_blocks_only = True


def partial_train_mode(model, policy, mode):
    # Evaluation mode does not disable autograd through frozen layers.
    model.backend.eval()
    for module in partial_modules(model, policy):
        module.train(mode)
