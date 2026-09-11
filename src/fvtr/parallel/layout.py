"""Pure, worker-safe scene plans. Flattening order is always time then camera."""

from dataclasses import dataclass
import random


@dataclass(frozen=True)
class SceneLayout:
    times: int
    cameras: int = 1
    axis: str = "time"

    def __post_init__(self):
        if self.times < 1 or self.cameras < 1 or self.axis not in ("time", "camera"):
            raise ValueError("Invalid time/camera scene layout")

    @property
    def frames(self):
        return self.times * self.cameras

    @property
    def units(self):
        return self.times if self.axis == "time" else self.cameras


@dataclass(frozen=True)
class ShardPlan:
    layout: SceneLayout
    ranks: tuple[int, ...]
    rank: int

    def __post_init__(self):
        if (
            self.rank not in self.ranks
            or not self.ranks
            or len(set(self.ranks)) != len(self.ranks)
        ):
            raise ValueError("Invalid SP rank group")
        if self.layout.units % self.size:
            raise ValueError(
                "Split axis must be divisible by SP size; no duplicate padding"
            )

    @property
    def size(self):
        return len(self.ranks)

    @property
    def local_rank(self):
        return self.ranks.index(self.rank)

    @property
    def reference_owner(self):
        return self.ranks[0]

    @property
    def local_times(self):
        return (
            self.layout.times // self.size
            if self.layout.axis == "time"
            else self.layout.times
        )

    @property
    def local_cameras(self):
        return (
            self.layout.cameras // self.size
            if self.layout.axis == "camera"
            else self.layout.cameras
        )

    @property
    def indices(self):
        per_rank = self.layout.units // self.size
        start = self.local_rank * per_rank
        owned = range(start, start + per_rank)
        return tuple(
            t * self.layout.cameras + c
            for t in range(self.layout.times)
            for c in range(self.layout.cameras)
            if (t if self.layout.axis == "time" else c) in owned
        )

    @property
    def gather_order(self):
        return tuple(
            i
            for rank in self.ranks
            for i in ShardPlan(self.layout, self.ranks, rank).indices
        )


def select_size(layout, world, allowed=(1, 2, 4, 8), mode="max", seed=3407, step=0):
    candidates = sorted(
        {s for s in allowed if s > 0 and world % s == 0 and layout.units % s == 0}
    )
    if not candidates:
        raise ValueError("No legal SP size; include SP=1 for short/odd sequences")
    if mode == "max":
        return max(candidates)
    if mode == "random":
        # No mutable global RNG or environment step counter; resume/worker previews agree.
        return random.Random(f"{seed}:{step}").choice(candidates)
    if mode == "fixed" and len(allowed) == 1 and allowed[0] in candidates:
        return allowed[0]
    raise ValueError("Use max/random or fixed with exactly one legal size")


def plan_for_rank(layout, world, rank, size):
    if not 0 <= rank < world or world % size:
        raise ValueError("Invalid world/rank/SP size")
    first = rank // size * size
    return ShardPlan(layout, tuple(range(first, first + size)), rank)


@dataclass(frozen=True)
class SceneSample:
    sample_index: int
    plan: ShardPlan


class SceneBatches:
    """Each active subgroup gets a distinct full scene before dataset-side slicing."""

    def __init__(
        self, start, total, batch, rank, world, layout, allowed, mode="max", seed=3407
    ):
        self.start, self.total, self.batch = start, total, batch
        self.rank, self.world, self.layout = rank, world, layout
        self.allowed, self.mode, self.seed = tuple(allowed), mode, seed

    def __iter__(self):
        offset = 0
        for micro in range(self.total):
            size = select_size(
                self.layout, self.world, self.allowed, self.mode, self.seed, micro
            )
            plan = plan_for_rank(self.layout, self.world, self.rank, size)
            first = offset + self.rank // size * self.batch
            if micro >= self.start:
                yield [SceneSample(first + i, plan) for i in range(self.batch)]
            offset += self.world // size * self.batch

    def __len__(self):
        return self.total - self.start
