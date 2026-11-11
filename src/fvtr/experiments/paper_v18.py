"""Three-node paper evidence suite; does not alter the eight-node main16 job."""

import copy
from pathlib import Path

import yaml

ARMS = ("dino_native", "dino_pool4", "fastvit_s4")
SEEDS = (3407, 3408)
STEPS = 2000
PARENTS = {
    "joint4": (
        "scannetpp_quality_v16_joint4_quality_20261106_01",
        1800,
        "d3dfac9fad9283f043ec8b5126a742413b4573d95a153aeb9268219c5bf885df",
    ),
    "joint8": (
        "scannetpp_quality_v16_joint8_quality_20261106_01",
        2000,
        "77969e4fab7922b814086590f5a79b7438291908e9e885c950c9aec513c71cc9",
    ),
}
INPUTS = {
    "four": {
        "experiment": "scannetpp_multiframe_v14_visibility_v2",
        "bundle": "2ebf92a1e40ad33647f1897ab59c9793d4474c08b274963a06a2f126a6a7dd86",
        "files": {
            "manifests/scannetpp.json": "04ac77ef6fc85f3342bb8a1a09bf4d8cda8e9602d5da509649c3bb6cc5720711",
            "manifests/scannetpp_eval_1v.json": "f714424f6ed7ae01c63da3b6b5b2d5127075d6d9f233e8d08caa9a4ce79af502",
            "manifests/scannetpp_eval_2v.json": "5b626b81666c69c5be6f6cde7b065882bdb1fa9f4656441e56b0ab658024ed56",
            "manifests/scannetpp_eval_4v.json": "2fa5e8601fbb4ef4eab2d42061ddcf3a3d4018cff35f10d27e12ec0939c627c5",
        },
    },
    "eight": {
        "experiment": "scannetpp_quality_v16_8v",
        "bundle": "490e34b7e6195ccdac3667e8bc0bd996609b3b165b06fd885e2defe53e65b247",
        "files": {
            "manifests/scannetpp.json": "25a227302b5759274d2892a94daf1a08dc7a6eecf06dd870a4db824f638e65b8",
            "manifests/scannetpp_eval_8v.json": "228cc9fa8116b2f78a5b87080058bdab496c48ddca0ec91cae334413ab9e12fe",
        },
    },
    "dl3dv": {
        "experiment": "dl3dv_joint_v9",
        "bundle": "32d8688f747f1030da7cdc0d3b25adb175a1753045db239bc7ffe5098b53f839",
        "files": {
            "manifests/dl3dv_full.json": "c3d0bc3d0a3d0f15488fbc29b611c53fc47441f022cf08e7c0a7342b0136ec61",
            "manifests/dl3dv_eval_windows.json": "97550c575778cfe7b51745a6cc6dc03380c6364748ee9f743818c01f097d62bc",
            "manifests/dl3dv_eval_windows_8v.json": None,
        },
    },
}


def phases(seeds=2):
    if seeds not in (1, 2):
        raise ValueError("Paper suite supports one or two complete matched seed groups")
    # Larger native-Omega probes come last; obtain useful evidence before expensive cases.
    return (
        ["native_joint8", "native_joint4", "omega_1v", "omega_2v"]
        + [f"control_{arm}_s{seed}" for seed in SEEDS[:seeds] for arm in ARMS]
        + ["omega_4v", "omega_8v"]
    )


def config(project, phase):
    project = Path(project)
    if phase not in phases():
        raise ValueError(f"Unknown paper phase: {phase}")
    if phase.startswith("control_"):
        arm, seed = phase.removeprefix("control_").rsplit("_s", 1)
        seed = int(seed)
        cfg = yaml.safe_load(
            (project / f"configs/dl3dv_control_{arm}.yaml").read_text()
        )
        cfg["data"].update(dataset="dl3dv", seed=seed)
        cfg["data"].pop("view_counts")
        cfg["data"].pop("view_scene_policy")
        cfg["data"]["manifest"] = "${PAPER_INPUT_CACHE}/dl3dv/manifests/dl3dv_full.json"
        cfg["evaluation"]["windows"] = (
            "${PAPER_INPUT_CACHE}/dl3dv/manifests/dl3dv_eval_windows.json"
        )
        cfg["evaluation"]["additional"][0].update(
            windows="${PAPER_INPUT_CACHE}/dl3dv/manifests/dl3dv_eval_windows_8v.json",
            every=500,
        )
        cfg["evaluation"].update(
            protocol_version=2,
            at_steps=[64],
            synchronized_errors=True,
            consolidate_windows=True,
            detail_metrics={"log_edge_threshold": 0.05},
        )
        cfg["train"].update(
            seed=seed,
            steps=STEPS,
            warmup_steps=100,
            save_every=500,
            eval_every=500,
            workers=2,
            prefetch_factor=1,
            depth_head_activation_checkpointing=True,
            ddp_gradient_as_bucket_view=True,
            release_gradients_after_step=True,
        )
        cfg["train"]["encoder_activation_checkpointing"] = arm == "fastvit_s4"
        cfg["capacity_initialization"] = "pretrained_base"
        if arm != "dino_native":
            cfg["model"].update(
                depth_upsampler={"type": "pixelshuffle", "scale": 4},
                depth_upsampler_seed=seed,
            )
            cfg["train"]["parameter_groups"].append(
                {
                    "name": "upsampler",
                    "prefixes": ["backend.depth_upsampler."],
                    "learning_rate": 1e-5,
                    "expected_parameters": 1123584,
                }
            )
        return cfg
    cfg = yaml.safe_load(
        (project / "configs/scannetpp_quality_v16_joint8.yaml").read_text()
    )
    cfg.pop("initialization")
    cfg["data"]["manifest"] = "${PAPER_INPUT_CACHE}/eight/manifests/scannetpp.json"
    cfg["evaluation"]["windows"] = (
        "${PAPER_INPUT_CACHE}/eight/manifests/scannetpp_eval_8v.json"
    )
    for spec in cfg["evaluation"]["additional"]:
        spec["windows"] = (
            f"${{PAPER_INPUT_CACHE}}/four/manifests/scannetpp_eval_{spec['views']}v.json"
        )
        spec["data_override"]["manifest"] = (
            "${PAPER_INPUT_CACHE}/four/manifests/scannetpp.json"
        )
    # Identical metrics across models. Training-only auxiliary losses do not compare architectures.
    cfg["train"]["loss_weights"] = {
        "depth": 1.0,
        "camera": 1.0,
        "gradient": 0.1,
        "point": 0.5,
    }
    cfg["evaluation"].pop("quality_diagnostics", None)
    cfg["evaluation"].pop("refinement_diagnostics", None)
    for key in ("quality_experiment", "quality_stage", "detail_experiment"):
        cfg["train"].pop(key, None)
    if phase.startswith("omega_"):
        views = int(phase.removeprefix("omega_").removesuffix("v"))
        cfg["model"] = {
            "name": "omega_reference",
            "encoder_checkpoint": cfg["model"]["omega_checkpoint"],
            "omega_checkpoint": cfg["model"]["omega_checkpoint"],
        }
        if views < 8:
            spec = next(
                item
                for item in cfg["evaluation"]["additional"]
                if item["views"] == views
            )
            cfg["data"].update(spec["data_override"], views=views)
            cfg["evaluation"]["windows"] = spec["windows"]
        cfg["evaluation"]["additional"] = []
        cfg["train"]["pose_metrics"] = views >= 2
    return cfg


def subset_measurement(document, protocol):
    result = copy.deepcopy(document)
    result["timing"] = [r for r in result["timing"] if r["protocol"] == protocol]
    result["quality"] = {protocol: result["quality"][protocol]}
    for rank in result["all_ranks"]:
        rank["timing"] = [r for r in rank["timing"] if r["protocol"] == protocol]
    return result
