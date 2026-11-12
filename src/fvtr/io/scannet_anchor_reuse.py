"""Reuse exact reviewed 4/8-view anchors, without repeating window selection.

The paper input pins cover the complete historical recipe, audit, records and
windows. This reuses those audited decisions; it does not perform a new pixel
audit or accept a newly selected snapshot merely because its hashes agree.
"""

import json
import time
from pathlib import Path
from types import SimpleNamespace

from fvtr.data.scannet_windows import EIGHT_POLICY, POLICY
from fvtr.experiments.paper_v18 import INPUTS

from . import dataset_preparation as shared
from .artifacts import atomic_json, sha256
from .dependencies import prepare_dependencies
from .experiment import fingerprint, read_optional_json, validate_ready
from .storage import Storage, join
from .visibility_geometry import PROTOCOL

MANIFEST = "manifests/scannetpp.json"
RECIPE = "source/recipe.json"


def _existing_ready(storage, roots, expected_bundle):
    found, errors = [], []
    for root in roots:
        try:
            ready = read_optional_json(storage, root, "ready.json")
        except Exception as exc:  # noqa: BLE001 - backend SDK transport errors vary.
            errors.append({"root": root, "error": str(exc)})
            continue
        if ready is None:
            continue
        validate_ready(ready, ready.get("recipe_sha256"))
        if ready["bundle_sha256"] != expected_bundle:
            raise ValueError(
                f"Published anchor differs from reviewed bundle: {root}; "
                "a new anchor requires an explicit reviewed pin"
            )
        found.append(ready)
    if not found:
        if errors:
            raise OSError(f"Cannot read published anchor: {errors}")
        raise FileNotFoundError(
            "Published four/eight-view anchor ready is required; "
            "native16 recovery does not rebuild anchor inputs"
        )
    if any(row != found[0] for row in found[1:]):
        raise ValueError("Published anchor ready mirrors disagree")
    return found[0]


def _validate_headers(local, source, recipe, spec, views):
    local, source = Path(local), Path(source)
    if sha256(local / "bundle.json") != spec["bundle"]:
        raise ValueError("Anchor bundle differs from reviewed immutable snapshot")
    for name, expected in spec["files"].items():
        if sha256(local / name) != expected:
            raise ValueError(f"Anchor protocol file differs: {name}")
    if json.loads((local / RECIPE).read_text(encoding="utf-8")) != recipe:
        raise ValueError("Anchor recipe changed during staging")
    parent = json.loads((source / MANIFEST).read_text(encoding="utf-8"))
    expected = {
        "schema": f"fvtr-scannetpp-multiframe-recipe-v{2 if views == 4 else 3}",
        "window_policy": POLICY if views == 4 else EIGHT_POLICY,
        "parent_manifest_sha256": sha256(source / MANIFEST),
        "parent_bundle_sha256": sha256(source / "bundle.json"),
        "scene_ids": [row["id"] for row in parent["scenes"]],
        "pair_geometry": dict(PROTOCOL),
    }
    for key, value in expected.items():
        if recipe.get(key) != value:
            raise ValueError(f"Anchor parent/protocol differs: {key}")


def stage_anchors(
    roots,
    local,
    source,
    *,
    views,
    nodes=1,
    node_rank=0,
    attempt_id="",
    workers=4,
    timeout=21600,
    backend="auto",
    interval=10,
    storage=None,
):
    """Stage pinned prerequisites; leader repairs mirrors before all-node reads.

    ``source`` must be the already staged/validated v11 parent. All bundle payloads
    are SHA-checked locally and at both destinations by the shared transaction.
    No camera parsing, raw frame read or window-policy enumeration occurs here.
    """
    if views not in (4, 8):
        raise ValueError("Reviewed anchor reuse supports only four/eight views")
    kind = "four" if views == 4 else "eight"
    spec = INPUTS[kind]
    storage = storage or Storage(backend, serialize_mox=True)
    local = Path(local)
    files = (
        MANIFEST,
        *[f"manifests/scannetpp_eval_{v}v.json" for v in (1, 2, 4, 8) if v <= views],
        "audit/multiframe.json",
        RECIPE,
    )
    started = time.monotonic()
    print(
        f"Reusing reviewed {views}-view anchors: node={node_rank}, "
        f"bundle={spec['bundle']}; no window selection or raw geometry audit",
        flush=True,
    )
    ready = _existing_ready(storage, roots, spec["bundle"])
    prepare_dependencies(
        local,
        [join(root, ready["snapshot"]) for root in roots],
        backend=backend,
        required=files,
        schema="fvtr-experiment-v1",
        bundle_sha256=spec["bundle"],
    )
    recipe = json.loads((local / RECIPE).read_text(encoding="utf-8"))
    validate_ready(ready, fingerprint(recipe))

    def validate(path, contract):
        _validate_headers(path, source, contract, spec, views)

    def no_rebuild(*args, **kwargs):
        raise FileNotFoundError("Published anchor disappeared; refusing to rebuild")

    validate(local, recipe)
    operations = SimpleNamespace(
        files=files,
        validate_payload=validate,
        read_source_index=no_rebuild,
        publish_snapshot=lambda st, rs, loc, rec: shared.publish_snapshot(
            st, rs, loc, rec, files, validate, reuse_existing=True
        ),
        stage_snapshot=lambda st, rs, loc, rec, mark, be: shared.stage_snapshot(
            st, rs, loc, rec, mark, be, files, validate
        ),
    )
    result = shared.prepare_inputs(
        roots,
        local,
        operations,
        recipe,
        nodes=nodes,
        node_rank=node_rank,
        attempt_id=attempt_id,
        workers=workers,
        timeout=timeout,
        backend=backend,
        interval=interval,
        storage=storage,
    )
    elapsed = time.monotonic() - started
    atomic_json(
        local / "anchor_reuse_receipt.json",
        {
            "schema": "fvtr-anchor-reuse-v1",
            "ready": result,
            "views": views,
            "reviewed_experiment": spec["experiment"],
            "roots": list(map(str, roots)),
            "node_rank": node_rank,
            "source_audit_rerun": False,
            "window_selection_rerun": False,
            "elapsed_seconds": elapsed,
        },
    )
    print(
        f"Reviewed {views}-view anchors verified at both destinations: "
        f"node={node_rank}, elapsed_seconds={elapsed:.1f}",
        flush=True,
    )
    return result
