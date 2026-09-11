"""Build a frozen index from online object listings and audit sampled geometry."""

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from fvtr.io.storage import Storage, join
from fvtr.data.dl3dv import MODALITIES, load_frame


def audit_scene(scene, roots, sample_count, backend):
    storage = Storage(backend)
    sets = {}
    for modality, (root, folder, ext) in MODALITIES.items():
        rows = storage.list(join(roots[root], scene, "dense", folder))
        sets[modality] = {
            r["uri"].rsplit("/", 1)[-1][: -len(ext)]
            for r in rows
            if not r["directory"] and r["uri"].endswith(ext)
        }
    common = sorted(set.intersection(*sets.values()))
    if len(common) < 8:
        raise ValueError(f"Only {len(common)} complete frames")
    details = []
    for i in sorted(
        set(np.linspace(0, len(common) - 1, sample_count, dtype=int).tolist())
    ):
        f = load_frame(storage, roots, scene, common[i])
        valid = f["valid"]
        d = f["depth"][valid]
        if not len(d):
            raise ValueError("No valid depth")
        details.append(
            dict(
                frame=common[i],
                shape=list(f["depth"].shape),
                valid_fraction=float(valid.mean()),
                depth_p01_p50_p99=np.quantile(d, [0.01, 0.5, 0.99]).tolist(),
                rotation_det=float(np.linalg.det(f["camera_to_world"][:3, :3])),
            )
        )
    split = (
        "val"
        if int(hashlib.sha256(scene.rsplit("/", 1)[-1].encode()).hexdigest()[:8], 16)
        % 10
        == 0
        else "train"
    )
    return dict(
        id=scene,
        split=split,
        frames=common,
        modality_counts={k: len(v) for k, v in sets.items()},
        incomplete_frames=len(set.union(*sets.values()) - set(common)),
        audit=details,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rgb-cam-root", required=True)
    p.add_argument("--depth-root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--max-scenes", type=int, default=32)
    p.add_argument("--samples-per-scene", type=int, default=3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--backend", default="auto")
    p.add_argument("--groups", default="1K,3K,5K,10K")
    a = p.parse_args()
    storage = Storage(a.backend)
    roots = dict(
        rgb_cam_root=a.rgb_cam_root.rstrip("/"), depth_root=a.depth_root.rstrip("/")
    )
    groups = a.groups.split(",")
    pools = []
    for group in groups:
        rows = storage.list(join(roots["rgb_cam_root"], group))
        pools.append(
            [
                group + "/" + r["uri"].rstrip("/").rsplit("/", 1)[-1]
                for r in rows
                if r["directory"]
            ]
        )
    candidates = []
    for i in range(max(map(len, pools))):
        for pool in pools:
            if i < len(pool):
                candidates.append(pool[i])
    selected = candidates[: a.max_scenes] if a.max_scenes else candidates
    scenes = []
    errors = []
    with concurrent.futures.ThreadPoolExecutor(a.workers) as executor:
        jobs = {
            executor.submit(audit_scene, s, roots, a.samples_per_scene, a.backend): s
            for s in selected
        }
        for job in concurrent.futures.as_completed(jobs):
            s = jobs[job]
            try:
                row = job.result()
                scenes.append(row)
                print(
                    s,
                    "frames",
                    len(row["frames"]),
                    "valid",
                    [round(x["valid_fraction"], 3) for x in row["audit"]],
                    flush=True,
                )
            except Exception as exc:
                errors.append(dict(scene=s, error=str(exc)))
                print(s, "EXCLUDED", str(exc), flush=True)
    manifest = dict(
        schema="fvtr-dl3dv-v1",
        roots=roots,
        depth_source="processed_colmap_mvs_unverified_provenance",
        metric_scale=False,
        depth_filter_quantile=0.98,
        camera_convention="opencv_camera_to_world",
        split_policy="scene_sha256_mod10_v1",
        created_unix=time.time(),
        scenes=sorted(scenes, key=lambda s: s["id"]),
        excluded=errors,
        audit_scope=dict(
            candidate_scenes=len(candidates),
            selected_scenes=len(selected),
            samples_per_scene=a.samples_per_scene,
            note="File listing covers indexed frames; pixel decoding covers sampled frames only.",
        ),
    )
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        "MANIFEST",
        len(scenes),
        "scenes",
        sum(len(s["frames"]) for s in scenes),
        "frames",
        len(errors),
        "excluded",
        flush=True,
    )
    if not scenes:
        raise RuntimeError("No usable scenes")


if __name__ == "__main__":
    main()
