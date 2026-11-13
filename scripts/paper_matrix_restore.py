"""Restore reviewed completed cell evidence from owner OBS into a fresh allocation."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import atomic_json
from fvtr.io.experiment import read_optional_json
from fvtr.io.storage import Storage, join
from fvtr.paper_eval.results import summarize, validate_cell_rows
from fvtr.paper_eval.study import digest


def restore(a):
    local = Path(a.local)
    plan = json.loads((local / "plan.json").read_text())
    storage = Storage()
    assigned = [
        (case, model, False)
        for case in plan["cases"]
        if case["node"] == a.node_rank
        for model in case["models"]
    ]
    if plan["extra_sp8_node"] == a.node_rank:
        case = next(
            case for case in plan["cases"] if case["id"] == plan["extra_sp8_case"]
        )
        assigned.append((case, "ours_sp8", True))
    for case, model, timing_only in assigned:
        name = case["id"] + "_" + model
        expected = {
            "plan_sha256": digest(plan),
            "case": case,
            "model": model,
            "schema": plan["schema"],
            "campaign": a.campaign,
        }
        value = read_optional_json(
            storage, join(a.owner_run, "cells", name), "cell.json"
        )
        if value is None or value.get("status") not in ("complete", "capacity_limit"):
            continue
        if value.get("identity") != expected:
            raise ValueError(f"Existing cell differs; use a new CAMPAIGN_ID: {name}")
        validate_cell_rows(value["replicas"], expected, timing_only=timing_only)
        checked = summarize(value["replicas"], timing_only=timing_only)
        if any(
            checked[key] != value.get(key) for key in ("status", "quality", "timing")
        ):
            raise ValueError(f"Stored cell aggregation differs: {name}")
        out = local / "cells" / name
        atomic_json(out / "cell.json", value)
        for row in value["replicas"]:
            atomic_json(out / f"replica{row['replica']}" / "result.json", row)
        atomic_json(
            out / "reuse.json",
            {
                "source": join(a.owner_run, "cells", name),
                "semantics": "historical immutable results; current summary copies republished; no repeated inference",
            },
        )
        print(f"Reused completed cell: {name} ({value['status']})", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("local", "campaign", "owner-run"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--node-rank", type=int, required=True)
    restore(p.parse_args())
