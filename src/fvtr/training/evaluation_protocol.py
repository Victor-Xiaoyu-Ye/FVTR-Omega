"""Pin independent evaluations to a completed run's data and metric protocol."""

import hashlib
import json

METRIC_PROTOCOL = "raw_shared_scene_scale_v1"


def evaluation_protocol(dataset, config, omega_sha256):
    result = dict(
        manifest_sha256=dataset.fingerprint,
        window_sha256=dataset.window_fingerprint,
        omega_sha256=omega_sha256,
        eval_samples=len(dataset),
        resolution=list(dataset.resolution),
        views=dataset.views,
        min_valid_fraction=dataset.min_valid_fraction,
        metric_protocol=METRIC_PROTOCOL,
        train=config["train"],
    )
    if config.get("evaluation", {}).get("detail_metrics") is not None:
        from .depth_detail import detail_policy

        result["detail_metrics"] = detail_policy(config["evaluation"]["detail_metrics"])
    if config.get("evaluation", {}).get("protocol_version", 1) == 2:
        windows = getattr(dataset, "windows", None)
        if not windows:
            raise ValueError(
                "Protocol 2 measurements require fixed scene/frame windows"
            )
        identities = [
            dict(scene_id=row["scene_id"], frame_ids=row["frame_ids"])
            for row in windows
        ]
        result["scene_frame_ids_sha256"] = hashlib.sha256(
            json.dumps(identities, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        result["protocol_version"] = 2
        result["spatial_protocol"] = dict(getattr(dataset, "window_metadata", {}))
    return result


def check_expected_protocol(actual, expected):
    mismatches = {
        key: dict(expected=value, actual=actual.get(key))
        for key, value in expected.items()
        if key not in actual or actual[key] != value
    }
    if mismatches:
        raise ValueError(f"Evaluation differs from pinned reference: {mismatches}")
