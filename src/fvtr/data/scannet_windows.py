"""Deterministic original-ID cliques/connected graphs, never repeated/padded frames."""

from itertools import combinations, pairwise

POLICY = "covisible4_v1"
EIGHT_POLICY = "covisible8_connected_v1"
SIXTEEN_POLICY = "covisible16_connected_v1"
POLICY_VIEWS = {POLICY: 4, EIGHT_POLICY: 8, SIXTEEN_POLICY: 16}


def windows_for_policy(scene, policy):
    if policy == POLICY:
        return four_view_windows(scene)
    if policy not in (EIGHT_POLICY, SIXTEEN_POLICY):
        raise ValueError("Unknown native multiframe policy")
    return _connected_windows(scene, POLICY_VIEWS[policy])


def eight_view_windows(scene):
    return _connected_windows(scene, 8)


def sixteen_view_windows(scene):
    return _connected_windows(scene, 16)


def _connected_windows(scene, views):
    """A four-view clique extended by locally redundant covisible frames.

    Each addition links to the previous frame AND at least one other retained
    frame. Every link is an audited pair (ordinal gap <=8). This yields a
    connected graph with redundant local support without demanding a tiny-baseline
    all-pairs eight-view clique. Deterministic bounded beam search avoids a greedy
    dead end; missing windows are explicit exclusions, never repeated frames.
    """
    edges = {tuple(p) for p in scene["training_pairs"]}
    idx = scene["source_indices"]
    neighbors = {}
    for a, b in edges:
        if not 0 < idx[b] - idx[a] <= 8:
            raise ValueError("Eight-view graph contains invalid original ordinals")
        neighbors.setdefault(a, []).append(b)
    positions = {f: i for i, f in enumerate(scene["frames"])}
    result = []
    for core in four_view_windows(scene, remaining_views=12 if views == 16 else 0):
        beam = [core]
        for _ in range(views - 4):
            expanded = [
                w + [n]
                for w in beam
                for n in neighbors.get(w[-1], ())
                if sum((f, n) in edges for f in w) >= 2
                # Native16 must not spend its beam on long terminal jumps that
                # cannot leave enough real frames. Keep the sealed8 policy intact.
                and (views == 8 or len(positions) - positions[n] >= views - len(w))
            ]
            beam = sorted(
                expanded,
                key=lambda w: (idx[w[-1]] - idx[w[0]], tuple(idx[f] for f in w)),
                reverse=True,
            )[:32]
            if not beam:
                break
        if beam and len(beam[0]) == views:
            result.append(beam[0])
    return result


def geometry_directions(scene, window, policy):
    if policy == POLICY:
        return [(i, j) for i in range(4) for j in range(4) if i != j]
    if (
        policy not in (EIGHT_POLICY, SIXTEEN_POLICY)
        or len(window) != POLICY_VIEWS[policy]
    ):
        raise ValueError("Unsupported directed-window geometry policy")
    edges = {tuple(p) for p in scene["training_pairs"]}
    return [
        (i, j)
        for i in range(len(window))
        for j in range(len(window))
        if i != j and (window[min(i, j)], window[max(i, j)]) in edges
    ]


def selected_edges(scene, windows):
    """Unique audited edges used anywhere in the retained windows, ordinal ordered."""
    edges = {tuple(p) for p in scene["training_pairs"]}
    selected = {
        pair for window in windows for pair in combinations(window, 2) if pair in edges
    }
    indices = scene["source_indices"]
    return sorted(selected, key=lambda pair: tuple(indices[f] for f in pair))


def four_view_windows(scene, *, remaining_views=0):
    """One spread-out clique per reference; every edge is a prior audited pair.

    All original ordinal gaps are <=8 and all six edges have bidirectional
    normalized covisibility >=.25. Pick largest minimum adjacent gap, then span,
    then original ordinals. A chain alone is insufficient evidence of covisibility.
    """
    edges = {tuple(pair) for pair in scene["training_pairs"]}
    indices = scene["source_indices"]
    positions = {f: i for i, f in enumerate(scene["frames"])}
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
                if len(positions) - positions[candidate[-1]] - 1 < remaining_views:
                    continue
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
