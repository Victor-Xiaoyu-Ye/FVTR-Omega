"""Reuse sealed records for module studies without any geometry/window search."""

import json
import time
from pathlib import Path

from fvtr.experiments.ablation_v19 import PARENT_RUN, PARENT_SHA, PARENT_STEP
from fvtr.paper_eval.study import BASE_HASHES, input_spec

from .artifacts import atomic_json, sha256, stage_checked, validate_checkpoint_pointer
from .dependencies import prepare_dependencies
from .inference_checkpoint import prepare_inference_checkpoint
from .storage import Storage, join


def checked(storage, target, sources, expected):
    target = Path(target)
    if target.is_file() and sha256(target) == expected:
        return "verified_local"
    return stage_checked(storage, target, sources, expected)


def stage_metadata(
    cache, owner, views, *, storage=None, reuse_dirs=(), output_root=None
):
    """Pin manifests, ordered lists and all training records for the 16-view arm."""
    storage = storage or Storage()
    spec = input_spec(views)
    local = Path(cache) / spec["experiment"]
    roots = [join(owner, "fvtr_omega/dependencies/experiments", spec["experiment"])]
    if output_root:
        roots.append(join(output_root, "fvtr_omega/inputs", spec["experiment"]))
    reuse = [Path(p) / spec["experiment"] for p in reuse_dirs]
    bundle = spec["bundle"]
    if bundle is None:
        locator = local / "locator.json"
        candidates = [str(locator)] + [str(p / "ready.json") for p in reuse]
        candidates += [join(r, "ready.json") for r in roots]
        errors = []
        for candidate in candidates:
            if not candidate.startswith("obs://") and not Path(candidate).is_file():
                continue
            try:
                ready = json.loads(storage.read_control(candidate))
                value = ready["bundle_sha256"]
                if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                    raise ValueError("Invalid bundle digest")
                if ready.get("snapshot") != f"snapshots/{value}":
                    raise ValueError("Invalid snapshot path")
                bundle = value
                break
            except Exception as exc:  # noqa: BLE001 - SDK-specific locator errors are reported per source.
                errors.append({"path": candidate, "error": str(exc)})
        if bundle is None:
            raise OSError(f"Cannot locate reviewed 16-view snapshot: {errors}")
    sources = [join(r, "snapshots", bundle) for r in roots]

    def stage(name, expected):
        old = [str(p / name) for p in reuse if (p / name).is_file()]
        return checked(
            storage, local / name, old + [join(s, name) for s in sources], expected
        )

    for name, expected in spec["files"].items():
        stage(name, expected)
    manifest = json.loads(
        (local / "manifests/scannetpp.json").read_text(encoding="utf-8")
    )
    scenes = [s for s in manifest["scenes"] if views == 16 or s["split"] == "val"]
    seen = set()
    started = time.monotonic()
    for i, scene in enumerate(scenes):
        scene_id = scene["id"]
        if scene_id in seen or "/" in scene_id or "\\" in scene_id or ".." in scene_id:
            raise ValueError("Invalid or duplicate sealed scene ID")
        seen.add(scene_id)
        if scene.get("record_path") != f"records/{scene_id}.json":
            raise ValueError(f"Invalid sealed record path: {scene_id}")
        stage("manifests/" + scene["record_path"], scene["record_sha256"])
        if i == 0 or (i + 1) % 25 == 0 or i + 1 == len(scenes):
            print(
                f"Sealed metadata {views}v: {i + 1}/{len(scenes)}; "
                f"elapsed={time.monotonic() - started:.1f}s; SHA verification only",
                flush=True,
            )
    atomic_json(
        local / "locator.json",
        {"bundle_sha256": bundle, "snapshot": f"snapshots/{bundle}"},
    )
    return {
        "local": str(local),
        "bundle_sha256": bundle,
        "files": spec["files"],
        "records": len(scenes),
        "training_records": views == 16,
        "source_audit_rerun": False,
    }


def prepare(cache, deps, owner, *, output_root=None, backend="auto", reuse_dirs=()):
    cache = Path(cache)
    base = prepare_dependencies(
        deps, [join(owner, "fvtr_omega/dependencies/v1")], backend
    )
    for key, name in (
        ("encoder_sha256", "fastvithd_apple.safetensors"),
        ("omega_sha256", "vggt_omega_1b_416_reproduce.pt"),
    ):
        if sha256(Path(deps) / "checkpoints" / name) != BASE_HASHES[key]:
            raise ValueError(f"Pretrained base differs: {key}")
    storage = Storage(backend)
    inputs = {
        str(v): stage_metadata(
            cache / "inputs",
            owner,
            v,
            storage=storage,
            reuse_dirs=reuse_dirs,
            output_root=output_root,
        )
        for v in (16, 8, 4, 2, 1)
    }
    receipt_path = cache / "joint4-source.json"
    roots = [join(owner, "fvtr_omega/runs", PARENT_RUN)]
    if output_root:
        roots.append(join(output_root, "fvtr_omega", PARENT_RUN))
    source = None
    if receipt_path.is_file():
        candidate = json.loads(receipt_path.read_text(encoding="utf-8"))
        pointer = validate_checkpoint_pointer(
            candidate["pointer"], candidate["pointer"].get("contract_sha256")
        )
        payload = Path(candidate["path"])
        if (
            candidate.get("schema") == "fvtr-inference-source-v1"
            and roots[0] in candidate.get("roots", [])
            and candidate.get("alias") == "final"
            and pointer["step"] == PARENT_STEP
            and pointer["sha256"] == PARENT_SHA
            and payload.is_file()
            and payload.stat().st_size == pointer["bytes"]
            and sha256(payload) == PARENT_SHA
        ):
            source = candidate
    if source is None:
        print("Staging fixed joint4 parent; no automatic parent selection", flush=True)
        source = prepare_inference_checkpoint(
            storage, roots, "final", cache / "checkpoint-cache", PARENT_SHA
        )
    if source["pointer"]["step"] != PARENT_STEP:
        raise ValueError("Joint4 source step changed")
    atomic_json(receipt_path, source)
    result = {
        "base": base,
        "inputs": inputs,
        "source": source,
        "source_receipt": str(receipt_path),
    }
    atomic_json(cache / "prepared.json", result)
    return result
