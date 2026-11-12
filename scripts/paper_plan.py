"""Launch ordering only; keep historical scientific configurations unchanged."""

from fvtr.experiments.paper_v18 import phases


def launch_phases(seeds=1, plan="full"):
    if plan == "full":
        return phases(seeds)
    if plan != "controls_followup" or seeds != 1:
        raise ValueError("controls_followup requires exactly one seed (3407)")
    # DINO native final2000 is imported as reviewed evidence, never launched.
    # Earlier native phases must not disappear when restarting after DINO.
    return [
        "control_dino_pool4_s3407",
        "control_fastvit_s4_s3407",
        "native_joint8",
        "native_joint4",
        "omega_1v",
        "omega_2v",
        "omega_4v",
        "omega_8v",
    ]
