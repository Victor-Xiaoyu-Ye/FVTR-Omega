"""Build a frozen index from online object listings and audit sampled geometry."""

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import sys
import time
import re
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from fvtr.io.storage import Storage, join
from fvtr.data.dl3dv import MODALITIES, load_frame, resize_frame
from fvtr.io.artifacts import atomic_json


def audit_scene(scene, roots, sample_count, backend, resolution=None):
    storage = Storage(backend, serialize_mox=True)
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
        resized = resize_frame(f, resolution) if resolution else f
        if resized["valid"].mean() < 0.01:
            raise ValueError("Sampled frame has less than 1% valid resized geometry")
        details.append(
            dict(
                frame=common[i],
                shape=list(f["depth"].shape),
                valid_fraction=float(valid.mean()),
                depth_p01_p50_p99=np.quantile(d, [0.01, 0.5, 0.99]).tolist(),
                rotation_det=float(np.linalg.det(f["camera_to_world"][:3, :3])),
                resized_valid_fraction=float(resized["valid"].mean()),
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
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--backend", default="auto")
    p.add_argument("--groups", default="1K,3K,5K,10K")
    p.add_argument("--resolution", type=int, nargs=2, default=[256, 448])
    p.add_argument(
        "--cache-dir",
        help="Reuse successful per-scene audits for this exact audit protocol",
    )
    p.add_argument(
        "--preserve-manifest",
        help="Require all earlier scene splits to remain unchanged",
    )
    a = p.parse_args()
    if (
        a.samples_per_scene < 1
        or a.max_scenes < 0
        or a.workers < 1
        or not 0 <= a.shard_index < a.num_shards
    ):
        p.error("Use positive samples-per-scene and nonnegative max-scenes (0 = all)")
    storage = Storage(a.backend)
    roots = dict(
        rgb_cam_root=a.rgb_cam_root.rstrip("/"), depth_root=a.depth_root.rstrip("/")
    )
    groups = (
        a.groups.split(",")
        if a.groups != "auto"
        else sorted(
            r["uri"].rstrip("/").rsplit("/", 1)[-1]
            for r in storage.list(roots["rgb_cam_root"])
            if r["directory"]
            and re.fullmatch(r"\d+K", r["uri"].rstrip("/").rsplit("/", 1)[-1])
        )
    )
    if not groups:
        raise ValueError("No DL3DV groups discovered")
    pools = []
    for group in groups:
        rows = storage.list(join(roots["rgb_cam_root"], group))
        pools.append(
            sorted(
                group + "/" + r["uri"].rstrip("/").rsplit("/", 1)[-1]
                for r in rows
                if r["directory"]
            )
        )
    candidates = []
    for i in range(max(map(len, pools))):
        for pool in pools:
            if i < len(pool):
                candidates.append(pool[i])
    selection = candidates[: a.max_scenes] if a.max_scenes else candidates
    selected = selection[a.shard_index :: a.num_shards]
    print(
        "AUDIT",
        len(candidates),
        "candidates; groups",
        groups,
        f"shard {a.shard_index}/{a.num_shards}: {len(selected)} scenes",
        flush=True,
    )
    protocol = dict(
        roots=roots, samples=a.samples_per_scene, resolution=a.resolution, version=2
    )
    protocol_hash = hashlib.sha256(
        json.dumps(protocol, sort_keys=True).encode()
    ).hexdigest()
    cache = Path(a.cache_dir) / protocol_hash if a.cache_dir else None

    def checked_scene(scene):
        path = (
            cache / (hashlib.sha256(scene.encode()).hexdigest() + ".json")
            if cache
            else None
        )
        if path and path.exists():
            value = json.loads(path.read_text(encoding="utf-8"))
            if value["id"] != scene:
                raise ValueError("Audit cache identity differs")
            return value
        value = audit_scene(scene, roots, a.samples_per_scene, a.backend, a.resolution)
        if path:
            atomic_json(path, value)
        return value

    scenes = []
    errors = []
    with concurrent.futures.ThreadPoolExecutor(a.workers) as executor:
        jobs = {executor.submit(checked_scene, s): s for s in selected}
        for completed, job in enumerate(concurrent.futures.as_completed(jobs), 1):
            s = jobs[job]
            try:
                row = job.result()
                scenes.append(row)
                print(
                    f"AUDIT [{completed}/{len(selected)}]",
                    s,
                    "frames",
                    len(row["frames"]),
                    "valid",
                    [round(x["valid_fraction"], 3) for x in row["audit"]],
                    flush=True,
                )
            except Exception as exc:
                errors.append(
                    dict(
                        scene=s,
                        error=str(exc),
                        kind="data"
                        if isinstance(exc, ValueError)
                        else "io_or_unexpected",
                    )
                )
                if not isinstance(exc, ValueError):
                    report = str(Path(a.output).with_suffix(".failed.json"))
                    atomic_json(
                        report,
                        dict(
                            status="failed",
                            completed=completed,
                            selected=len(selected),
                            errors=errors,
                        ),
                    )
                    print(f"AUDIT ERROR [{completed}/{len(selected)}] {s}", flush=True)
                    traceback.print_exc()
                    for pending in jobs:
                        pending.cancel()
                    raise RuntimeError(
                        f"I/O or unexpected audit failure; no manifest published. See {report}"
                    ) from exc
                print(
                    f"AUDIT [{completed}/{len(selected)}]",
                    s,
                    "EXCLUDED",
                    str(exc),
                    flush=True,
                )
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
            groups=groups,
            resolution=a.resolution,
            protocol_sha256=protocol_hash,
            note="File listing covers indexed frames; pixel decoding covers sampled frames only.",
            shard_index=a.shard_index,
            num_shards=a.num_shards,
            selection_sha256=hashlib.sha256(json.dumps(selection).encode()).hexdigest(),
            selection_scenes=len(selection),
            selected_ids=selected,
        ),
    )
    identities = [s["id"].rsplit("/", 1)[-1] for s in scenes]
    if len(identities) != len(set(identities)):
        raise ValueError(
            "Duplicate scene identities across groups; resolve before publishing"
        )
    if a.preserve_manifest:
        old = json.loads(Path(a.preserve_manifest).read_text(encoding="utf-8"))
        current = {s["id"]: s["split"] for s in scenes}
        for previous in old["scenes"]:
            if previous["id"] in selection and previous["id"] not in selected:
                continue
            if current.get(previous["id"]) != previous["split"]:
                raise ValueError(
                    f"Prior scene disappeared or changed split: {previous['id']}"
                )
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(out, manifest)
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
    if not scenes and selected:
        raise RuntimeError("No usable scenes")


if __name__ == "__main__":
    main()
