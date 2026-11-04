"""Deterministic original-ID four-view cliques, never repeated/padded frames."""

from itertools import combinations, pairwise

POLICY = "covisible4_v1"


def four_view_windows(scene):
    """One spread-out clique per reference; every edge is a prior audited pair.

    All original ordinal gaps are <=8 and all six edges have bidirectional
    normalized covisibility >=.25. Pick largest minimum adjacent gap, then span,
    then original ordinals. A chain alone is insufficient evidence of covisibility.
    """
    edges = {tuple(pair) for pair in scene["training_pairs"]}
    indices = scene["source_indices"]
    neighbors = {}
    for first, second in edges:
        neighbors.setdefault(first, []).append(second)
    windows = []
    for first in scene["frames"]:
        candidates = []
        for rest in combinations(sorted(neighbors.get(first, []), key=indices.get), 3):
            if all(pair in edges for pair in combinations(rest, 2)):
                candidate = [first, *rest]
                ordinals = [indices[f] for f in candidate]
                if not all(0 < b - a <= 8 for a, b in combinations(ordinals, 2)):
                    raise ValueError(
                        "Four-view graph contains invalid original ordinals"
                    )
                score = (
                    min(b - a for a, b in pairwise(ordinals)),
                    ordinals[-1] - ordinals[0],
                    tuple(ordinals),
                )
                candidates.append((score, candidate))
        if candidates:
            windows.append(max(candidates)[1])
    return windows


def fixed_anchors(windows, count):
    if len(windows) < count:
        return []
    # References are unique by construction, spread through the original sequence.
    if count == 1:
        return [windows[0]]
    return [windows[i * (len(windows) - 1) // (count - 1)] for i in range(count)]
