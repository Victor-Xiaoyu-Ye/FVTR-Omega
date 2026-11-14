"""Explicit warmup/joint policies for the native-detail campaign."""

from fvtr.detail_losses import CONFIG as DETAIL
from fvtr.models.detail_recovery import CONFIG as RECOVERY
from fvtr.models.module_ablation import apply_module_ablation, validate_policy
from fvtr.models.trainability import configure_joint
from fvtr.quality_losses import CONFIG as QUALITY


def configure_quality_training(model, train):
    if train.get("quality_experiment") is None:
        return
    stage = train.get("quality_stage")
    if train["quality_experiment"] != 1 or stage not in ("warmup", "joint"):
        raise ValueError("Quality experiment requires explicit warmup or joint stage")
    if getattr(model.backend, "detail_recovery", None) is None:
        raise ValueError("Quality experiment requires detail recovery")
    if getattr(model, "module_ablation", None) is not None and stage != "joint":
        raise ValueError("Module ablation requires joint training from a common parent")
    model.quality_warmup = stage == "warmup"
    configure_joint(model, model.joint_finetune)
    if model.quality_warmup:
        model.requires_grad_(False)
        head = model.backend.dense_head
        modules = [getattr(head.scratch, f"refinenet{i}") for i in range(1, 5)]
        modules += [
            head.proj,
            model.backend.depth_upsampler,
            model.backend.depth_skip,
            model.backend.detail_recovery,
        ]
        for module in modules:
            module.requires_grad_(True)
    apply_module_ablation(model)
    model.train()


def quality_contract(cfg, contract):
    if cfg["train"].get("quality_experiment") is None:
        if (
            cfg["model"].get("detail_recovery")
            or "quality" in cfg["train"]["loss_weights"]
        ):
            raise ValueError("Detail recovery needs the explicit quality experiment")
        return False
    if (
        contract["schema"] != "fvtr-training-v10"
        or cfg["train"]["quality_experiment"] != 1
        or cfg["train"].get("quality_stage") not in ("warmup", "joint")
        or cfg["model"].get("detail_recovery") != RECOVERY
        or cfg["train"]["loss_weights"].get("quality") != QUALITY
        or cfg["train"]["loss_weights"].get("detail") != DETAIL
        or cfg["evaluation"].get("consolidate_windows") is not True
        or cfg["evaluation"].get("refinement_diagnostics")
        or cfg["train"].get("recovery_experiment") is not None
    ):
        raise ValueError("Invalid native-detail quality experiment contract")
    contract["schema"] = "fvtr-training-v12"
    contract["quality_experiment_version"] = 1
    contract["evaluation"]["consolidate_windows"] = True
    if cfg["model"].get("module_ablation") is not None:
        validate_policy(cfg["model"]["module_ablation"])
        if cfg["train"]["quality_stage"] != "joint":
            raise ValueError("Module ablation requires joint training")
        contract["module_ablation_version"] = 1
    return True
