"""Bounded exact KD-tree queries; batching does not change greedy center order."""

import time

import numpy as np
from scipy.spatial import cKDTree


def greedy_keep(points, density, *, batch_size=512, neighbor_budget=1_000_000):
    if batch_size < 1 or neighbor_budget < 1:
        raise ValueError("Positive DTU query bounds are required")
    tree = cKDTree(points)
    keep = np.ones(len(points), dtype=bool)
    last = time.monotonic()
    for start in range(0, len(points), batch_size):
        candidates = np.flatnonzero(keep[start : start + batch_size]) + start
        counts = tree.query_ball_point(points[candidates], density, return_length=True)
        offset = 0
        while offset < len(candidates):
            end, count = offset + 1, int(counts[offset])
            while end < len(candidates) and count + counts[end] <= neighbor_budget:
                count += int(counts[end])
                end += 1
            selected = candidates[offset:end]
            selected = selected[keep[selected]]
            # A single dense center can contain N neighbors; never materialize
            # more than max(N, neighbor_budget) neighbors in one query.
            neighbors = tree.query_ball_point(
                points[selected], density, return_sorted=False, workers=1
            )
            for index, nearby in zip(selected, neighbors, strict=True):
                if keep[index]:
                    keep[nearby] = False
                    keep[index] = True
            offset = end
        if time.monotonic() - last > 20:
            print(
                f"DTU radius thinning: {min(start + batch_size, len(points))}/{len(points)}",
                flush=True,
            )
            last = time.monotonic()
    return keep


def nearest_distances(reference, query, max_dist, label, batch_size=65536):
    """Distances >= max_dist may be infinity: every reported metric excludes them.

    F-score thresholds (1/2/5 mm) are strictly below the 20 mm cap. An exact
    bounded nearest-neighbor search therefore preserves all metric values and
    outlier counts while avoiding needless traversal for remote predictions.
    """
    tree = cKDTree(reference)
    distances = np.empty(len(query), dtype=np.float64)
    last = time.monotonic()
    for start in range(0, len(query), batch_size):
        end = min(start + batch_size, len(query))
        distances[start:end] = tree.query(
            query[start:end], workers=1, distance_upper_bound=max_dist
        )[0]
        if time.monotonic() - last > 20:
            print(f"DTU {label} nearest distances: {end}/{len(query)}", flush=True)
            last = time.monotonic()
    return distances
