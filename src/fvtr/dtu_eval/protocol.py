"""Explicit external-domain protocol, distinct from the official 49-view board."""

from fvtr.paper_eval.study import digest

SCANS = (
    1,
    4,
    9,
    10,
    11,
    12,
    13,
    15,
    23,
    24,
    29,
    32,
    33,
    34,
    48,
    49,
    62,
    75,
    77,
    110,
    114,
    118,
)
SCENES = tuple(f"scan{x}" for x in SCANS)
SOURCE = (
    "obs://yw-ads-training-gy1/data/external/x00445638/data/"
    "train_spatial/open_datasets/DTU"
)


def protocol(views):
    if views not in (4, 16):
        raise ValueError("DTU supports explicit fixed 4/16-view protocols only")
    # Rounded uniform camera indices; reference camera 33 is included once.
    sixteen = [33, 0, 3, 6, 10, 13, 16, 19, 22, 26, 29, 35, 38, 42, 45, 48]
    return {
        "schema": "fvtr-dtu-fixed-view-v1",
        "views": views,
        "camera_indices": sixteen if views == 16 else [33, 0, 16, 48],
        "scenes": list(SCENES),
        "lighting": 3,
        "input": "native_rgb_only_symmetric_zero_padding_64_16_14",
        "reference": "camera_index_33_first",
        "gt_use": "evaluation_only_never_model_input",
        "alignment": "vendored_da3_ransac_camera_center_sim3_seed42_10iterations",
        "fusion": "unposed_predicted_K_and_poses_GT_mask_applied_all_frames",
        "mask": "depth_visual_uint8_gt10_nearest_to_native_rgb",
        "point_cap": 4_000_000,
        "sampling_seed": 42,
        "down_dense_mm": 0.2,
        "boundary_patch_mm": 60,
        "outlier_threshold_mm": 20,
        "surface": "DTU_ObsMask_accuracy_Plane_completeness_unsquared_mm",
        "official_49_view_reproduction": False,
        "upstream_training_exposure": "not_claimed_unseen",
        "dense_depth_ground_truth": False,
    }


def identity(views):
    return digest(protocol(views))
