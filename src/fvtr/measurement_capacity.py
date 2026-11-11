"""Explicit device-OOM evidence for optional native-reference inference points."""

import torch


class MeasurementCapacityLimit(RuntimeError):
    def __init__(self, errors):
        self.errors = errors
        super().__init__(
            f"Native reference inference exceeded device capacity: {errors}"
        )


def device_oom(exc):
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    # Do not downgrade IO, host allocation, HCCL, precision or arbitrary runtime errors.
    return isinstance(exc, RuntimeError) and any(
        text in str(exc).lower() for text in ("npu out of memory", "cuda out of memory")
    )


def capacity_call(runtime, action):
    result, error = None, None
    try:
        result = action()
    except Exception as exc:
        error = {
            "rank": runtime.rank,
            "device_oom": device_oom(exc),
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    errors = runtime.all_objects(error)
    failed = [row for row in errors if row is not None]
    if failed:
        if all(row["device_oom"] for row in failed):
            raise MeasurementCapacityLimit(errors)
        raise RuntimeError(f"Inference failed (not a capacity result): {errors}")
    return result
