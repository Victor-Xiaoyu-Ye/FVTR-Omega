"""Decode every fixed validation window before publishing the protocol.

Optional repair is a recorded, deterministic protocol-construction operation.
The published loader never substitutes windows during evaluation or training.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.data.dl3dv import DL3DVOnline
from fvtr.geometry import normalize_targets
from fvtr.io.artifacts import atomic_json, sha256
from fvtr.io.storage import Storage


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--windows", required=True)
    p.add_argument("--report", required=True)
    p.add_argument("--backend", default="auto")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--repair", action="store_true")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--report-only", action="store_true")
    a = p.parse_args()
    if not 0 <= a.shard_index < a.num_shards or (a.repair and a.report_only):
        p.error("Invalid shard assignment, or repair with report-only")
    torch.set_num_threads(1)
    protocol = json.loads(Path(a.windows).read_text(encoding="utf-8"))
    dataset = DL3DVOnline(
        a.manifest,
        "val",
        views=protocol["views"],
        resolution=protocol["resolution"],
        backend=a.backend,
        window_manifest=a.windows,
    )
    dataset.storage = Storage(a.backend, serialize_mox=True)
    before = sha256(a.windows)
    groups = {}
    for index, window in enumerate(protocol["windows"]):
        groups.setdefault(window["scene_id"], []).append(index)

    def check_scene(item):
        scene_id, indices = item
        scene = dataset.by_scene[scene_id]
        frames = scene["frames"]
        used = {tuple(protocol["windows"][i]["frame_ids"]) for i in indices}
        valid, rejected = [], []
        for index in indices:
            candidate = protocol["windows"][index]
            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [
                        protocol["seed"],
                        index,
                        int(hashlib.sha256(scene_id.encode()).hexdigest()[:8], 16),
                    ]
                )
            )
            for attempt in range(17 if a.repair else 1):
                try:
                    ids = [frames.index(f) for f in candidate["frame_ids"]]
                    sample = dataset._load_window(scene, ids, index)
                    target = normalize_targets(
                        torch.utils.data.default_collate([sample])
                    )
                    valid.append(
                        dict(
                            index=index,
                            window=candidate,
                            scale=float(target["scale"][0]),
                            valid_fraction=float(target["valid"].float().mean()),
                        )
                    )
                    break
                except OSError as exc:
                    # An I/O failure must not change the evaluation population.
                    rejected.append(
                        dict(
                            index=index,
                            attempt=attempt,
                            window=candidate,
                            error=str(exc),
                            kind="io",
                        )
                    )
                    return dict(
                        scene_id=scene_id, valid=valid, rejected=rejected, failed=True
                    )
                except ValueError as exc:
                    rejected.append(
                        dict(
                            index=index,
                            attempt=attempt,
                            window=candidate,
                            error=str(exc),
                        )
                    )
                    if attempt == (16 if a.repair else 0):
                        return dict(
                            scene_id=scene_id,
                            valid=valid,
                            rejected=rejected,
                            failed=True,
                        )
                    limit = min(
                        protocol["max_stride"],
                        max(1, (len(frames) - 1) // max(1, protocol["views"] - 1)),
                    )
                    for _ in range(100):
                        stride = int(rng.integers(1, limit + 1))
                        start = int(
                            rng.integers(len(frames) - (protocol["views"] - 1) * stride)
                        )
                        chosen = tuple(
                            frames[start + j * stride] for j in range(protocol["views"])
                        )
                        if chosen not in used:
                            used.add(chosen)
                            candidate = dict(scene_id=scene_id, frame_ids=list(chosen))
                            break
                    else:
                        raise ValueError("No unique repair candidate")
        return dict(scene_id=scene_id, valid=valid, rejected=rejected, failed=False)

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        results = []
        assigned = sorted(groups.items())[a.shard_index :: a.num_shards]
        for count, result in enumerate(pool.map(check_scene, assigned), 1):
            results.append(result)
            if count % 25 == 0 or result["failed"]:
                print(
                    f"Verified shard {a.shard_index}: {count}/{len(assigned)} scenes; failed={sum(r['failed'] for r in results)}",
                    flush=True,
                )
    failures = [r for r in results if r["failed"]]
    rejected = [r for scene in results for r in scene["rejected"]]
    report = dict(
        status="failed" if failures else "verified",
        source_windows_sha256=before,
        scenes=len(results),
        windows=sum(len(r["valid"]) for r in results),
        rejected=rejected,
        failed_scenes=[r["scene_id"] for r in failures],
        shard_index=a.shard_index,
        num_shards=a.num_shards,
        verified_indices=sorted(row["index"] for r in results for row in r["valid"]),
    )
    if not failures and not a.report_only:
        for scene in results:
            for row in scene["valid"]:
                protocol["windows"][row["index"]] = row["window"]
        protocol["verification"] = dict(
            all_windows_decoded=True,
            normalized_geometry_checked=True,
            rejected_candidates=rejected,
            repair_policy="deterministic same-scene candidates, recorded before protocol publication",
        )
        atomic_json(a.windows, protocol)
        report["windows_sha256"] = sha256(a.windows)
    atomic_json(a.report, report)
    print(json.dumps(report), flush=True)
    if failures:
        raise ValueError("Some evaluation scenes have no verified window protocol")


if __name__ == "__main__":
    main()
