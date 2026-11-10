"""CPU export of trusted torch_npu 2.7 checkpoints without importing NPU runtime.

Ascend/pytorch v2.7.1 torch_npu/utils/storage.py serializes a CPU tensor's
storage/offset/size/stride and an extra NPU format tag. Its CPU load branch
rebuilds that strided tensor and does not perform any format conversion.
This adapter implements only that branch; it is not an NPU runtime substitute.
Source: https://github.com/Ascend/pytorch/blob/v2.7.1/torch_npu/utils/storage.py
"""

import pickle
import types
import torch


def rebuild_cpu(storage, offset, size, stride, requires_grad, hooks, npu_format):
    # Legacy records still require TypedStorage to recover dtype/element offset.
    # Inspect its backing storage as upstream does; TypedStorage.device emits a
    # deprecation warning. Do not replace the reconstruction's typed argument.
    backing = getattr(storage, "_untyped_storage", storage)
    if backing.device.type != "cpu" or not isinstance(npu_format, (int, bool)):
        raise ValueError("Only CPU-backed NPU checkpoint tensor records are supported")
    return torch._utils._rebuild_tensor_v2(
        storage, offset, size, stride, requires_grad, hooks
    )


class CpuUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("torch_npu.utils.storage", "_rebuild_npu_tensor"):
            return rebuild_cpu
        if (module, name) == ("torch_npu.npu._format", "Format"):
            return int
        return super().find_class(module, name)


def load_trusted_cpu(path):
    """Caller must pin and verify SHA256 of a trusted own-run artifact first."""
    module = types.ModuleType("fvtr_cpu_checkpoint_pickle")
    module.Unpickler = CpuUnpickler
    module.load = pickle.load
    # torch_npu's mmap loader requires str even where upstream accepts PathLike.
    return torch.load(
        str(path),
        map_location="cpu",
        weights_only=False,
        mmap=True,
        pickle_module=module,
    )
