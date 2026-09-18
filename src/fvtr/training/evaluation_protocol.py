"""Pin independent evaluations to a completed run's data and metric protocol."""

METRIC_PROTOCOL = "raw_shared_scene_scale_v1"


def evaluation_protocol(dataset, config, omega_sha256):
    return dict(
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


def check_expected_protocol(actual, expected):
    mismatches = {
        key: dict(expected=value, actual=actual.get(key))
        for key, value in expected.items()
        if key not in actual or actual[key] != value
    }
    if mismatches:
        raise ValueError(f"Evaluation differs from pinned reference: {mismatches}")
