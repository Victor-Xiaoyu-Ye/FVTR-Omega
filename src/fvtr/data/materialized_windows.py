"""Check sealed window contents without replaying the canonical beam search.

This is a structural reader check, not proof that a list is the producer's exact
canonical output. The caller must verify the record SHA and manifest/recipe
identity; preparation is responsible for generating and sealing that exact list.
Validation costs O(F + E + W * V**2) and returns the original ordered list.
"""

from itertools import combinations, pairwise

from .scannet_windows import POLICY_VIEWS


def validate_materialized_windows(scene, policy):
    """Validate frame identities, ordinals and audited connectivity of saved windows.

    An empty list is valid here. Whether a scene must have a usable window belongs
    to the caller's manifest/coverage contract. No windows are generated, sorted,
    repaired or silently excluded by this check.
    """
    if policy not in POLICY_VIEWS:
        raise ValueError("Unknown native multiframe policy")
    if not isinstance(scene, dict):
        raise TypeError("Materialized windows require a scene record")
    name = scene.get("id", "<unnamed>")

    def invalid(reason):
        raise ValueError(f"Invalid materialized windows: {name}: {reason}")

    frames = scene.get("frames")
    indices = scene.get("source_indices")
    windows = scene.get("training_windows")
    if not isinstance(frames, list) or any(
        not isinstance(frame, str) or not frame for frame in frames
    ):
        invalid("frames must be a list of original frame IDs")
    frame_set = set(frames)
    if len(frame_set) != len(frames):
        invalid("duplicate original frame IDs")
    if not isinstance(indices, dict) or set(indices) != frame_set:
        invalid("original frame/source ordinal identities differ")
    ordinals = [indices[frame] for frame in frames]
    if any(type(index) is not int or index < 0 for index in ordinals) or any(
        first >= second for first, second in pairwise(ordinals)
    ):
        invalid("source ordinals must be strictly increasing original integers")
    if "frame_entries" in scene:
        entries = scene["frame_entries"]
        if not isinstance(entries, dict) or set(entries) != frame_set:
            invalid("frame entries differ from original frame IDs")
        for frame in frames:
            entry = entries[frame]
            if (
                not isinstance(entry, dict)
                or type(entry.get("source_index")) is not int
                or entry["source_index"] != indices[frame]
            ):
                invalid(f"frame entry source ordinal differs: {frame}")
    if not isinstance(windows, list):
        invalid("training_windows must be a materialized list")
    pairs = scene.get("training_pairs")
    if not isinstance(pairs, list):
        invalid("training_pairs must be an audited list")
    edges = set()
    for pair in pairs:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(not isinstance(f, str) or f not in frame_set for f in pair)
        ):
            invalid("audited pair contains an invalid original frame ID")
        edge = tuple(pair)
        if edge in edges or not 0 < indices[pair[1]] - indices[pair[0]] <= 8:
            invalid("audited pair is duplicated or has invalid original ordinals")
        edges.add(edge)

    previous_reference = -1
    seen = set()
    views = POLICY_VIEWS[policy]
    for number, window in enumerate(windows):
        if (
            not isinstance(window, list)
            or len(window) != views
            or any(not isinstance(f, str) or f not in frame_set for f in window)
        ):
            invalid(f"window {number} has invalid length or original frame IDs")
        key = tuple(window)
        values = [indices[frame] for frame in window]
        if len(set(window)) != views or any(a >= b for a, b in pairwise(values)):
            invalid(f"window {number} repeats or reorders original frames")
        if key in seen or values[0] <= previous_reference:
            invalid(f"window {number} repeats or reorders a reference")
        seen.add(key)
        previous_reference = values[0]
        if any(edge not in edges for edge in combinations(window[:4], 2)):
            invalid(f"window {number} lacks an audited initial four-view clique")
        for offset in range(4, views):
            frame = window[offset]
            if (window[offset - 1], frame) not in edges or sum(
                (prior, frame) in edges for prior in window[:offset]
            ) < 2:
                invalid(f"window {number} lacks redundant audited connectivity")
    return windows
