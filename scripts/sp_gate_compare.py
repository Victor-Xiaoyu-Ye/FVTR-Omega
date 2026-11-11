"""Strict, observable comparisons used only by the disposable SP device gate."""

import json

import numpy as np
import torch

from sp_gate_policy import RTOL, ATOL


def strict_fp32(device):
    """Set this diagnostic process only; capacity/training run in fresh processes.

    Disabling autocast alone does not disable NPU convolution HF32. The pinned
    torch_npu 2.7.1 APIs and defaults are documented in:
    https://github.com/Ascend/pytorch/blob/v2.7.1/torch_npu/npu/npu_config.py
    """
    before = {"matmul_precision": torch.get_float32_matmul_precision()}
    torch.set_float32_matmul_precision("highest")
    if device.type == "npu":
        import torch_npu

        def read():
            value = torch_npu._C._npu_getOption("ACL_PRECISION_MODE")
            return dict(
                conv_allow_hf32=bool(torch.npu.conv.allow_hf32),
                matmul_allow_hf32=bool(torch.npu.matmul.allow_hf32),
                precision_mode=value.decode() if value else None,
            )

        before.update(read())
        torch.npu.conv.allow_hf32 = False
        torch.npu.matmul.allow_hf32 = False
        torch.npu.set_option({"ACL_PRECISION_MODE": "must_keep_origin_dtype"})
        after = read()
        if after != dict(
            conv_allow_hf32=False,
            matmul_allow_hf32=False,
            precision_mode="must_keep_origin_dtype",
        ):
            raise RuntimeError(f"Strict NPU FP32 settings did not take effect: {after}")
    elif device.type == "cuda":
        before.update(
            conv_allow_tf32=torch.backends.cudnn.allow_tf32,
            matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        )
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        after = dict(conv_allow_tf32=False, matmul_allow_tf32=False)
    else:
        after = {}
    after["matmul_precision"] = torch.get_float32_matmul_precision()
    return dict(
        device=device.type,
        torch_version=str(torch.__version__),
        before=before,
        after=after,
    )


def tensor_difference(
    actual, expected, *, exact=False, rtol=RTOL, atol=ATOL, reference_floor=0.0
):
    """JSON-sized evidence, computed on CPU; never retain device activations."""
    actual, expected = actual.detach().cpu(), expected.detach().cpu()
    row = dict(shape=list(actual.shape), dtype=str(actual.dtype))
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return dict(
            row,
            passed=False,
            expected_shape=list(expected.shape),
            expected_dtype=str(expected.dtype),
        )
    rtol, atol = (0, 0) if exact else (rtol, atol)
    close = torch.isclose(actual, expected, rtol=rtol, atol=atol)
    floating = actual.is_floating_point() or actual.is_complex()
    if reference_floor and not exact:
        close |= (actual - expected).abs() <= atol + rtol * reference_floor
        row["elementwise_reference_floor"] = reference_floor
    finite = torch.isfinite(actual) & torch.isfinite(expected)
    mismatch = ~close
    count = int(mismatch.sum())
    row.update(
        passed=count == 0,
        rtol=rtol,
        atol=atol,
        elements=actual.numel(),
        mismatched=count,
        nonfinite=int((~finite).sum()),
    )
    if floating:
        error = (actual - expected).abs()
        safe = torch.where(finite, error, 0)
        row["max_abs"] = float(safe.max()) if safe.numel() else 0.0
        row["mean_abs"] = float(safe.sum() / finite.sum().clamp_min(1))
        if not exact and safe.numel():
            row["max_tolerance_ratio"] = float(
                (
                    safe
                    / (
                        atol + rtol * expected.abs().clamp_min(reference_floor)
                    ).clamp_min(atol)
                )
                .nan_to_num()
                .max()
            )
        if count:
            index = int(mismatch.flatten().to(torch.uint8).argmax())
            row["first_flat_index"] = index
            row["actual_at_first"] = str(actual.flatten()[index].item())
            row["expected_at_first"] = str(expected.flatten()[index].item())
    else:
        row["max_abs"] = float(count > 0)
    return row


def close(actual, expected, name, *, exact=False, differences=None):
    if torch.is_tensor(expected):
        actual, expected = actual.detach().cpu(), expected.detach().cpu()
        try:
            torch.testing.assert_close(
                actual,
                expected,
                rtol=0 if exact else RTOL,
                atol=0 if exact else ATOL,
                msg=lambda message: f"{name}: {message}",
            )
        except AssertionError as exc:
            row = tensor_difference(actual, expected, exact=exact)
            if differences is not None:
                differences[name] = row
            raise AssertionError(f"{name}: {json.dumps(row)}\n{exc}") from exc
        if differences is not None:
            differences[name] = tensor_difference(actual, expected, exact=exact)
    elif isinstance(expected, np.ndarray):
        if not np.array_equal(actual, expected):
            raise AssertionError(f"{name}: arrays differ")
    elif isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise AssertionError(f"{name}: keys differ")
        for key in expected:
            close(
                actual[key],
                expected[key],
                f"{name}.{key}",
                exact=exact,
                differences=differences,
            )
    elif isinstance(expected, (tuple, list)):
        if len(actual) != len(expected):
            raise AssertionError(f"{name}: lengths differ")
        for i, (a, e) in enumerate(zip(actual, expected)):
            close(a, e, f"{name}.{i}", exact=exact, differences=differences)
    elif actual != expected:
        raise AssertionError(f"{name}: values differ")
