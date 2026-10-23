"""Pin balanced per-scene windows independently of training ranks and world size."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import atomic_json, sha256


def make_windows(manifest, per_scene=4, views=2, max_stride=8, seed=3407):
    windows = []
    for scene in sorted(manifest["scenes"], key=lambda s: s["id"]):
        if scene["split"] != "val":
            continue
        frames = scene["frames"]
        limit = min(max_stride, (len(frames) - 1) // max(1, views - 1))
        if views == 1 and frames:
            limit = 1
        if limit < 1:
            raise ValueError(f"Too few frames in {scene['id']}")
        scene_seed = int(hashlib.sha256(scene["id"].encode()).hexdigest()[:16], 16)
        rng = np.random.default_rng(np.random.SeedSequence([seed, scene_seed]))
        # Stratify start positions over the sequence; each scene has equal weight.
        chosen = set()
        for i in range(per_scene):
            stride = int(np.rint(np.geomspace(1, limit, per_scene)[i]))
            starts = len(frames) - (views - 1) * stride
            lo, hi = i * starts // per_scene, (i + 1) * starts // per_scene
            start = int(rng.integers(lo, max(lo + 1, hi)))
            ids = tuple(start + j * stride for j in range(views))
            if ids in chosen:
                raise ValueError(
                    f"Cannot form unique balanced windows for {scene['id']}"
                )
            chosen.add(ids)
            windows.append(
                dict(scene_id=scene["id"], frame_ids=[frames[j] for j in ids])
            )
    if not windows:
        raise ValueError("No validation scenes")
    return windows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--windows-per-scene", type=int, default=4)
    p.add_argument("--views", type=int, default=2)
    p.add_argument("--max-stride", type=int, default=8)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--resolution", type=int, nargs=2, default=[256, 448])
    a = p.parse_args()
    if a.views < 1 or min(a.windows_per_scene, a.max_stride) < 1:
        p.error("Require views >= 1 and positive window count/stride")
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    windows = make_windows(manifest, a.windows_per_scene, a.views, a.max_stride, a.seed)
    atomic_json(
        a.output,
        dict(
            schema="fvtr-eval-windows-v1",
            manifest_sha256=sha256(a.manifest),
            views=a.views,
            resolution=a.resolution,
            seed=a.seed,
            windows_per_scene=a.windows_per_scene,
            max_stride=a.max_stride,
            windows=windows,
        ),
    )
    print("Pinned", len(windows), "validation windows")


if __name__ == "__main__":
    main()
