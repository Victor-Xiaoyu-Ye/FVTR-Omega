"""Autograd collectives for replicated compact backends and local dense heads."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.distributed as dist

_OBSERVER = ContextVar("fvtr_sp_collective_observer", default=None)


@contextmanager
def observe_collectives(callback):
    """Opt-in separate inference profiling; no timing synchronization by default."""
    token = _OBSERVER.set(callback)
    try:
        yield
    finally:
        _OBSERVER.reset(token)


def _check(parallel):
    if parallel.size > 1 and (not dist.is_initialized() or parallel.group is None):
        raise RuntimeError("SP collectives require a created scene process group")


class _GatherFrames(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, parallel, dim):
        ctx.parallel, ctx.dim = parallel, dim
        ctx.local_frames = value.shape[dim]
        chunks = [torch.empty_like(value) for _ in range(parallel.size)]

        def communicate():
            dist.all_gather(chunks, value.contiguous(), group=parallel.group)

        observer = _OBSERVER.get()
        if observer is None:
            communicate()
        else:
            observer("all_gather", value, communicate)
        return torch.cat(chunks, dim=dim)

    @staticmethod
    def backward(ctx, gradient):
        # Every replicated backend contributes to EVERY input frame. Slicing
        # before reducing would mix different frames and silently lose terms.
        gradient = gradient.contiguous().clone()
        dist.all_reduce(gradient, op=dist.ReduceOp.SUM, group=ctx.parallel.group)
        local = gradient.narrow(
            ctx.dim, ctx.parallel.rank * ctx.local_frames, ctx.local_frames
        ).contiguous()
        return local, None, None


def gather_frames(value, parallel, dim=1):
    """Gather compact frames in global order; backward SUM then local slice.

    Only compact tokens/poses belong here, never native RGB, dense GT or depth.
    Global-world DDP and reconstruction_loss_sp supply the matching scaling.
    """
    _check(parallel)
    if parallel.size == 1:
        return value
    if not -value.ndim <= dim < value.ndim:
        raise ValueError("Invalid gather dimension")
    return _GatherFrames.apply(value, parallel, dim % value.ndim)


class _SceneSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, parallel):
        ctx.parallel = parallel
        result = value.contiguous().clone()
        dist.all_reduce(result, op=dist.ReduceOp.SUM, group=parallel.group)
        return result

    @staticmethod
    def backward(ctx, gradient):
        result = gradient.contiguous().clone()
        dist.all_reduce(result, op=dist.ReduceOp.SUM, group=ctx.parallel.group)
        return result, None


def scene_sum(value, parallel):
    """Differentiable SUM forward AND backward, not an identity-gradient sum.

    A single invocation on local loss contributions makes every rank report the
    same global scene loss. Its backward sums the replicated losses' adjoints,
    giving the factor SP needed before global-world DDP averaging. Do not add
    another SP multiplier, nor use a data-parallel-only DDP reducer with it.
    """
    _check(parallel)
    return value if parallel.size == 1 else _SceneSum.apply(value, parallel)


@torch.no_grad()
def sum_detached(value, parallel):
    """Scene SUM for counts, target statistics and reporting (no autograd)."""
    _check(parallel)
    result = value.detach().contiguous().clone()
    if parallel.size > 1:
        dist.all_reduce(result, op=dist.ReduceOp.SUM, group=parallel.group)
    return result
