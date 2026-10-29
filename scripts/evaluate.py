"""Evaluate original Omega on the exact fixed windows used by adapter training."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import yaml
from fvtr.data.factory import create_dataset
from fvtr.io.artifacts import Publisher, atomic_json, sha256
from fvtr.io.storage import Storage
from fvtr.models import build_model
from fvtr.training.evaluation import evaluate
from fvtr.training.evaluation_protocol import (
    check_expected_protocol,
    evaluation_protocol,
)
from fvtr.training.runtime import Runtime
from fvtr.training.trainer import move


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    a = p.parse_args()
    text = os.path.expandvars(Path(a.config).read_text(encoding="utf-8"))
    if "${" in text:
        raise ValueError("Unresolved environment variable")
    cfg = yaml.safe_load(text)
    rt = Runtime(cfg["runtime"]["device"])
    rt.seed(cfg["train"]["seed"])
    storage = Storage(cfg["data"].get("backend", "auto"))
    dataset = create_dataset(
        split="val", **cfg["data"], window_manifest=cfg["evaluation"]["windows"]
    )
    output = Path(cfg["runtime"]["output_dir"])
    roots = cfg["runtime"]["destinations"]
    if len(set(roots)) != 2:
        raise ValueError("Two output destinations required")
    # Do not mix this result with a previous evaluation or a training run.
    error = None
    if rt.rank == 0:
        try:
            if (output / "result.json").exists() or (output / "run.json").exists():
                raise FileExistsError("Use a new evaluation RUN_NAME")
            for root in roots:
                found = (
                    storage.list(root)
                    if root.startswith("obs://") or Path(root).exists()
                    else []
                )
                if any(
                    row["uri"].rstrip("/").rsplit("/", 1)[-1] != "launcher"
                    for row in found
                ):
                    raise FileExistsError(
                        f"Evaluation destination already exists: {root}"
                    )
        except Exception as exc:
            error = str(exc)
    errors = rt.all_objects(error)
    if any(errors):
        rt.close()
        raise RuntimeError(errors)
    local = output if rt.rank == 0 else output / "workers" / f"rank{rt.rank}"
    destinations = (
        roots
        if rt.rank == 0
        else [r.rstrip("/") + f"/workers/rank{rt.rank}" for r in roots]
    )
    pub = Publisher(
        local, destinations, storage, cfg["runtime"].get("sync_seconds", 60)
    )
    status = "failed"
    pub.start()
    try:
        protocol = evaluation_protocol(
            dataset, cfg, sha256(cfg["model"]["omega_checkpoint"])
        )
        expected = cfg["evaluation"].get("expected_protocol", {})
        rt.require_consensus(
            dict(actual=protocol, expected=expected), "Evaluation protocol"
        )
        check_expected_protocol(protocol, expected)
        atomic_json(
            local / "run.json",
            dict(
                config=cfg,
                rank=rt.rank,
                world=rt.world,
                **protocol,
            ),
        )
        if rt.rank == 0:
            print(
                f"Evaluation protocol verified: {len(dataset)} fixed windows, "
                f"{rt.world} ranks, model={cfg['model']['name']}",
                flush=True,
            )
        model = build_model(cfg["model"]).to(rt.device)
        result = evaluate(model, dataset, cfg, rt, pub, 0, move)
        if rt.rank == 0:
            atomic_json(
                output / "result.json",
                dict(
                    result,
                    model=cfg["model"]["name"],
                    window_sha256=dataset.window_fingerprint,
                    evaluation_protocol=protocol,
                    protocol="raw shared-scene-scale pseudo-geometry metrics; no per-frame alignment",
                ),
            )
            print(json.dumps(result), flush=True)
        status = "complete"
    finally:
        atomic_json(local / "rank_status.json", dict(rank=rt.rank, status=status))
        try:
            pub.close()
        finally:
            rt.close()


if __name__ == "__main__":
    main()
