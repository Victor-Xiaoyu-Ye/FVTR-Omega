"""Stateless, rank-consistent view counts for mixed-view scene training."""

import hashlib
import json


def validate_view_counts(counts):
    if counts is None:
        return None
    if (
        not isinstance(counts, (list, tuple))
        or not counts
        or any(type(n) is not int or n < 2 for n in counts)
        or list(counts) != sorted(set(counts))
    ):
        raise ValueError("view_counts must be distinct increasing integers >= 2")
    return tuple(counts)


def views_for_update(update, counts, seed):
    counts = validate_view_counts(counts)
    if counts is None or update < 0:
        raise ValueError("A nonnegative update and explicit view counts are required")
    if update < len(counts):
        return counts[update]  # Exercise every shape during the initial smoke run.
    key = f"fvtr-view-schedule-v1:{seed}:{update}".encode()
    draw = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
    return counts[draw % len(counts)]


def build_scene_pools(scenes, counts, policy):
    """Choose a scene from the requested view pool before any frame/IO draws."""
    counts = validate_view_counts(counts)
    if counts is None or policy not in ("require_all", "eligible_by_views"):
        raise ValueError("Mixed-view scene sampling requires an explicit valid policy")
    if not scenes or any(len(s["frames"]) < counts[0] for s in scenes):
        raise ValueError("Every scene must support at least the minimum view count")
    short = [s for s in scenes if len(s["frames"]) < counts[-1]]
    if policy == "require_all" and short:
        raise ValueError(
            "Mixed views would exclude scenes from the pinned catalog: "
            f"{len(short)} scenes have fewer than {counts[-1]} frames"
        )
    pools = {v: [s for s in scenes if len(s["frames"]) >= v] for v in counts}
    if any(not pool for pool in pools.values()):
        raise ValueError("Every configured view count must have an eligible scene")
    report = dict(
        version=1,
        policy=policy,
        total_scenes=len(scenes),
        eligible_scenes_by_views={str(v): len(pool) for v, pool in pools.items()},
        pool_scene_ids_sha256={
            str(v): hashlib.sha256(
                json.dumps([s["id"] for s in pool], separators=(",", ":")).encode()
            ).hexdigest()
            for v, pool in pools.items()
        },
        scenes_below_max_views=[
            dict(
                scene_id=s["id"],
                frames=len(s["frames"]),
                eligible_views=[v for v in counts if v <= len(s["frames"])],
            )
            for s in short
        ],
    )
    return pools, report
