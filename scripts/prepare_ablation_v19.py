"""Stage reviewed metadata and the fixed joint4 parent, then render both probes."""

import argparse
import os
import sys
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from fvtr.experiments.ablation_v19 import ARMS, config, plan, trusted_four
from fvtr.io.ablation_inputs import prepare
from fvtr.io.artifacts import atomic_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=ARMS)
    p.add_argument("--cache", required=True)
    p.add_argument("--deps", required=True)
    p.add_argument("--owner", required=True)
    p.add_argument("--output-root", required=True)
    p.add_argument("--config-output", required=True)
    p.add_argument("--backend", default="auto")
    a = p.parse_args()
    runtime = {
        key: os.environ[key]
        for key in ("FVTR_RUN_DIR", "FVTR_CURRENT_OUTPUT", "FVTR_MIRROR_OUTPUT")
    }
    cache_parent = Path(a.cache).parent
    reuse_dirs = [cache_parent / "experiments", cache_parent / "paper-matrix-cache"]
    prepared = prepare(
        a.cache,
        a.deps,
        a.owner,
        output_root=a.output_root,
        backend=a.backend,
        reuse_dirs=reuse_dirs,
    )
    cfg = config(
        PROJECT,
        a.mode,
        inputs=prepared["inputs"],
        deps=a.deps,
        source_receipt=prepared["source_receipt"],
        output=runtime["FVTR_RUN_DIR"],
        destinations=[runtime["FVTR_CURRENT_OUTPUT"], runtime["FVTR_MIRROR_OUTPUT"]],
    )
    output = Path(a.config_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for path, value in (
        (output, cfg),
        (output.with_name("trusted4.yaml"), trusted_four(cfg, prepared["inputs"])),
    ):
        tmp = path.with_suffix(".yaml.partial")
        tmp.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
        os.replace(tmp, path)
    atomic_json(
        output.with_name("ablation-preparation.json"),
        {
            "schema": "fvtr-ablation-preparation-v1",
            "study": plan(),
            "mode": a.mode,
            "inputs": prepared["inputs"],
            "parent": prepared["source"]["pointer"],
            "source_audit_rerun": False,
        },
    )
    print(
        f"Ablation inputs verified; config={output}; trusted4={output.with_name('trusted4.yaml')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
