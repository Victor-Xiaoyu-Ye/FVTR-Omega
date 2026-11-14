"""Explicit retraining interventions with the complete checkpoint state retained.

The full constructor and tensor inventory never depend on the intervention. Only
forward routing and trainability change, so a common parent remains strictly
loadable and unaffected branches keep identical initialization and RNG order.
"""

MODES = ("full", "no_scene_context", "no_query_context", "no_spatial_recovery")


def validate_policy(policy):
    if policy is None:
        return "full"
    if (
        not isinstance(policy, dict)
        or set(policy) != {"version", "mode"}
        or type(policy["version"]) is not int
        or policy["version"] != 1
        or policy["mode"] not in MODES
    ):
        raise ValueError("Unsupported module_ablation policy")
    return policy["mode"]


def apply_module_ablation(model):
    """Reapply after joint tuning, which otherwise unfreezes every parameter."""
    policy = getattr(model, "module_ablation", None)
    mode = validate_policy(policy)
    if policy is None:
        return
    backend = model.backend
    for name in ("hr_memory", "scene_tokens", "depth_skip", "detail_recovery"):
        if getattr(backend, name, None) is None:
            raise ValueError(f"Module ablation requires the complete {name} state")
    backend.module_ablation_mode = mode
    backend.hr_memory.local_context_only = mode == "no_scene_context"
    disabled = {
        "full": (),
        "no_scene_context": ("scene_tokens",),
        "no_query_context": ("hr_memory", "scene_tokens"),
        "no_spatial_recovery": ("depth_skip", "detail_recovery"),
    }[mode]
    for name in disabled:
        getattr(backend, name).requires_grad_(False)
