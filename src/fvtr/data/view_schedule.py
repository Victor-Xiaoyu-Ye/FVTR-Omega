"""Stateless, rank-consistent view counts for mixed-view scene training."""

import hashlib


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
