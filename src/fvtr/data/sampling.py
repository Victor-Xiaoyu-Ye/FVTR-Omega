"""Versioned training-only handling of windows with insufficient geometry."""


class InsufficientGeometryError(ValueError):
    def __init__(self, message, *, details=None):
        super().__init__(message)
        self.details = details


def geometry_sampling_policy(options=None):
    options = options or {}
    if set(options) - {"policy", "max_attempts"}:
        raise ValueError("Unknown geometry sampling option")
    policy = options.get("policy", "error")
    attempts = options.get("max_attempts", 1)
    if policy not in ("error", "resample_same_scene"):
        raise ValueError(f"Unknown geometry sampling policy: {policy}")
    if type(attempts) is not int or not 1 <= attempts <= 64:
        raise ValueError("Geometry sampling max_attempts must be an integer in [1, 64]")
    if policy == "error" and attempts != 1:
        raise ValueError("The error policy has exactly one attempt")
    return dict(version=1, policy=policy, max_attempts=attempts)
