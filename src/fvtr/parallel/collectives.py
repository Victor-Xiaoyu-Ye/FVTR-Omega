"""Autograd collectives and serialized SP/DDP phases, including HCCL fallback."""

import torch
import torch.distributed as dist

from .layout import ShardPlan


class _Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, dim, group, size, rank):
        ctx.dim, ctx.group, ctx.size, ctx.rank = dim, group, size, rank
        gathered = [torch.empty_like(value) for _ in range(size)]
        dist.all_gather(gathered, value.contiguous(), group=group)
        return torch.cat(gathered, dim=dim)

    @staticmethod
    def backward(ctx, grad):
        # Reduce identical GLOBAL slices first. Slicing before all_reduce is wrong.
        # Full all_reduce also avoids the source repo's HCCL reduce_scatter overlap issue.
        summed = grad.contiguous().clone()
        dist.all_reduce(summed, op=dist.ReduceOp.SUM, group=ctx.group)
        return (
            summed.chunk(ctx.size, dim=ctx.dim)[ctx.rank].contiguous(),
            None,
            None,
            None,
            None,
        )


class SceneContext:
    def __init__(self, plan: ShardPlan, group=None):
        self.plan, self.group = plan, group
        if plan.size > 1 and (not dist.is_initialized() or group is None):
            raise ValueError("A real initialized SP process group is required")

    def gather(self, value, dim=1):
        if self.plan.size == 1:
            return value
        return _Gather.apply(
            value, dim, self.group, self.plan.size, self.plan.local_rank
        )

    def describe(self):
        return dict(
            ranks=list(self.plan.ranks),
            rank=self.plan.rank,
            sp_size=self.plan.size,
            group_local_rank=self.plan.local_rank,
            reference_owner=self.plan.reference_owner,
            reference_sequence_index=0,
            local_sequence_indices=list(self.plan.indices),
            time_count=self.plan.layout.times,
            camera_count=self.plan.layout.cameras,
            split_axis=self.plan.layout.axis,
        )

    def gather_frames(self, value):
        gathered = self.gather(value, 1)
        order = torch.tensor(self.plan.gather_order, device=value.device).argsort()
        return gathered.index_select(1, order)

    def sum(self, value):
        # Statistics/denominators only. Gradient-bearing context uses gather().
        result = value.detach().clone()
        if self.plan.size > 1:
            dist.all_reduce(result, group=self.group)
        return result

    def mean_loss(self, numerator, denominator):
        """Local contribution with global denominators; logs expose the global value."""
        denominator = self.sum(denominator).clamp_min(1)
        local = numerator / denominator
        global_value = self.sum(numerator.detach()) / denominator
        return local + (global_value - local.detach())

    def reference_camera(self, local_cameras):
        value = local_cameras[:, 0].detach().clone()
        if self.plan.size > 1:
            dist.broadcast(value, src=self.plan.reference_owner, group=self.group)
        return value

    def verify_batch(self, batch):
        expected = list(self.plan.indices)
        if batch["sequence_indices"].tolist() != [expected] * len(batch["scene_id"]):
            raise ValueError("Dataset shard indices differ from the active scene plan")
        if self.plan.size > 1:
            signatures = [None] * self.plan.size
            own = (batch["scene_id"], batch["sample_index"].tolist(), self.plan.layout)
            dist.all_gather_object(signatures, own, group=self.group)
            if any(signature != own for signature in signatures):
                raise ValueError(
                    "Ranks in an SP group received different scenes/layouts"
                )


class SceneGroups:
    def __init__(self, world, allowed):
        self.world = world
        self.groups = {}
        # ALL global ranks create ALL groups in exactly this order, even unused ones.
        for size in sorted(set(allowed)):
            if size < 1 or world % size:
                raise ValueError("Every configured SP size must divide the world")
            if size == 1:
                continue
            for first in range(0, world, size):
                ranks = tuple(range(first, first + size))
                self.groups[ranks] = dist.new_group(list(ranks))

    def context(self, plan):
        return SceneContext(plan, self.groups.get(plan.ranks))


@torch.no_grad()
def synchronize_model(model):
    if not dist.is_initialized():
        return
    for value in list(model.parameters()) + list(model.buffers()):
        dist.broadcast(value, src=0)


@torch.no_grad()
def average_gradients(parameters, bucket_bytes=16 * 1024**2):
    """Run only after ALL autograd/SP collectives; no DDP reducer overlap."""
    if not dist.is_initialized():
        return
    bucket, count, dtype = [], 0, None

    def flush():
        if not bucket:
            return
        flat = torch.cat([p.grad.flatten() for p in bucket])
        dist.all_reduce(flat)
        flat /= dist.get_world_size()
        offset = 0
        for parameter in bucket:
            parameter.grad.copy_(
                flat[offset : offset + parameter.numel()].view_as(parameter)
            )
            offset += parameter.numel()

    for parameter in parameters:
        if not parameter.requires_grad:
            continue
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
        size = parameter.numel() * parameter.element_size()
        if bucket and (dtype != parameter.dtype or count + size > bucket_bytes):
            flush()
            bucket, count = [], 0
        bucket.append(parameter)
        count, dtype = count + size, parameter.dtype
    flush()
