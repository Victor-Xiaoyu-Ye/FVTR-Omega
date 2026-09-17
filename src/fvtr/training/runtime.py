import datetime
import os
import random

import numpy as np
import torch
import torch.distributed as dist


class Runtime:
    def __init__(self, device="npu"):
        self.rank = int(os.getenv("RANK", "0"))
        self.world = int(os.getenv("WORLD_SIZE", "1"))
        self.local_rank = int(os.getenv("LOCAL_RANK", "0"))
        if device == "npu":
            import torch_npu  # noqa: F401 - registers the NPU backend

            torch.npu.set_device(self.local_rank)
            backend = "hccl"
        elif device == "cuda":
            torch.cuda.set_device(self.local_rank)
            backend = "nccl"
        elif device == "cpu":
            backend = "gloo"
        else:
            raise ValueError(device)
        self.device = torch.device(
            device if device == "cpu" else f"{device}:{self.local_rank}"
        )
        if self.world > 1:
            dist.init_process_group(
                backend=backend, timeout=datetime.timedelta(minutes=10)
            )

    def sync(self):
        if self.device.type != "cpu":
            getattr(torch, self.device.type).synchronize()

    def barrier(self):
        if self.world > 1:
            dist.barrier()

    def all_objects(self, value):
        if self.world == 1:
            return [value]
        result = [None] * self.world
        dist.all_gather_object(result, value)
        return result

    def require_consensus(self, value, label):
        values = self.all_objects(value)
        if any(other != values[0] for other in values[1:]):
            raise ValueError(
                f"{label} differs across ranks; check code, input snapshots and configuration on every node"
            )

    def reduce(self, value, average=True, maximum=False):
        # Ascend 910B has no general FP64 tensor path.
        tensor = torch.as_tensor(value, dtype=torch.float32, device=self.device).clone()
        if self.world > 1:
            dist.all_reduce(
                tensor, op=dist.ReduceOp.MAX if maximum else dist.ReduceOp.SUM
            )
            if average and not maximum:
                tensor /= self.world
        return tensor.cpu()

    def seed(self, seed):
        seed += self.rank
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if self.device.type != "cpu":
            getattr(torch, self.device.type).manual_seed_all(seed)

    def rng_state(self):
        result = dict(
            python=random.getstate(),
            numpy=np.random.get_state(),
            torch=torch.get_rng_state(),
        )
        if self.device.type != "cpu":
            result["device"] = getattr(torch, self.device.type).get_rng_state()
        return result

    def restore_rng(self, state):
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if "device" in state:
            getattr(torch, self.device.type).set_rng_state(state["device"])

    def close(self):
        if self.world > 1 and dist.is_initialized():
            dist.destroy_process_group()
