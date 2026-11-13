"""Publish one node receipt, then collect immutable matrix cells with a deadline."""

import argparse
import html
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import Publisher, atomic_json, sha256
from fvtr.io.storage import Storage, join
from fvtr.paper_eval.results import comparison, validate_cell_rows
from fvtr.paper_eval.study import digest


def publish_node(a, storage):
    folder = Path(a.local) / "node-receipt"
    node = json.loads((Path(a.local) / "node.json").read_text())
    node["cell_hashes"] = {
        name: sha256(Path(a.local) / "cells" / name / "cell.json")
        for name in node.get("cells", [])
    }
    atomic_json(folder / "node.json", node)
    node["attempt"] = a.attempt
    atomic_json(folder / "node.json", node)
    Publisher(
        folder,
        [
            join(root, "attempts", a.attempt, "nodes", str(a.node_rank))
            for root in (a.owner_run, a.output_run)
        ],
        storage,
    ).close(timeout_seconds=300)


def main(a):
    storage = Storage()
    publish_node(a, storage)
    if a.publish_only:
        return
    deadline = time.monotonic() + a.timeout
    while True:
        available = {
            row["uri"].rstrip("/").rsplit("/", 1)[-1]
            for row in storage.list(join(a.owner_run, "attempts", a.attempt, "nodes"))
        }
        if all(str(i) in available for i in range(a.nodes)):
            nodes = []
            for i in range(a.nodes):
                try:
                    nodes.append(
                        json.loads(
                            storage.read_control(
                                join(
                                    a.owner_run,
                                    "attempts",
                                    a.attempt,
                                    "nodes",
                                    str(i),
                                    "node.json",
                                )
                            )
                        )
                    )
                except FileNotFoundError:
                    break
            if len(nodes) == a.nodes:
                break
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Matrix node completion timed out; present node prefixes={sorted(available)}"
            )
        print(
            f"Matrix collection node {a.node_rank}: waiting for {a.nodes} node receipts; present={len(available)}",
            flush=True,
        )
        time.sleep(30)
    if a.node_rank != 0:
        return
    plan = json.loads((Path(a.local) / "plan.json").read_text())
    if any(n.get("status") != "complete" for n in nodes):
        raise RuntimeError(f"One or more matrix nodes failed: {nodes}")
    if any(n.get("plan_sha256") != digest(plan) for n in nodes):
        raise ValueError("Matrix code/plan identity differs across nodes")
    if any(
        n.get("attempt") != a.attempt or n.get("node") != i for i, n in enumerate(nodes)
    ):
        raise ValueError("Node receipt attempt/ownership mismatch")
    expected = {
        case["id"] + "_" + model: (case, model, case["node"])
        for case in plan["cases"]
        for model in case["models"]
    }
    sp_case = next(
        case for case in plan["cases"] if case["id"] == plan["extra_sp8_case"]
    )
    expected[plan["extra_sp8_case"] + "_ours_sp8"] = (
        sp_case,
        "ours_sp8",
        plan["extra_sp8_node"],
    )
    cells = {}
    for node in nodes:
        if len(node["cells"]) != len(set(node["cells"])) or set(node["cells"]) != set(
            node["cell_hashes"]
        ):
            raise ValueError("Node receipt cell list/hash coverage differs")
        for name, expected_sha in node["cell_hashes"].items():
            if name in cells:
                raise ValueError("Duplicated matrix cell ownership")
            if name not in expected or expected[name][2] != node["node"]:
                raise ValueError(f"Matrix cell node ownership differs: {name}")
            raw = storage.read_bytes(join(a.owner_run, "cells", name, "cell.json"))
            import hashlib

            if hashlib.sha256(raw).hexdigest() != expected_sha:
                raise ValueError(f"Published matrix cell changed: {name}")
            cell = json.loads(raw)
            case, model, _ = expected[name]
            identity = cell["identity"]
            required = {
                "plan_sha256": digest(plan),
                "case": case,
                "model": model,
                "schema": plan["schema"],
            }
            if any(identity.get(key) != value for key, value in required.items()):
                raise ValueError(f"Published cell identity differs: {name}")
            validate_cell_rows(
                cell["replicas"], identity, timing_only=model == "ours_sp8"
            )
            cells[name] = cell
    if set(cells) != set(expected):
        raise ValueError(
            f"Matrix cell coverage differs: missing={sorted(set(expected) - set(cells))}"
        )
    report = Path(a.local) / "report"
    status = (
        "complete"
        if all(c["status"] != "failed" for c in cells.values())
        else "partial_failed"
    )
    comparisons = {
        case["id"] + "_vs_" + model: comparison(
            cells[case["id"] + "_ours"], cells[case["id"] + "_" + model]
        )
        for case in plan["cases"]
        for model in ("omega", "da3")
    }
    atomic_json(
        report / "matrix.json",
        {
            "schema": "fovea3r-paper-matrix-report-v1",
            "status": status,
            "plan": plan,
            "cells": cells,
            "comparisons": comparisons,
            "node_receipts": nodes,
            "inference_only": True,
            "comparison_policy": "same case/node/device/software only; no pooled cross-hardware speedups",
        },
    )
    lines = [
        "<!doctype html><meta charset='utf-8'><title>Fovea3R matched evaluation</title>",
        "<style>body{font:16px system-ui;max-width:1500px;margin:40px auto;color:#183342}table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}pre{white-space:pre-wrap}</style>",
        "<h1>Fovea3R · matched inference and geometry</h1>",
        "<p>48 fixed windows per cell. Shared window scale, first-camera gauge. Cloud metrics use sampled visible surfaces, not the full ScanNet++ mesh benchmark.</p>",
        "<p>Inference timing excludes reads, resize, weight loading and scoring. Model-specific padding is recorded. Missing results are not zero scores.</p>",
        "<table><tr><th>Cell</th><th>Status</th><th>Quality</th></tr>",
    ]
    for name, cell in sorted(cells.items()):
        lines.append(
            f"<tr><td>{html.escape(name)}</td><td>{cell['status']}</td><td><pre>{html.escape(json.dumps(cell['quality'], ensure_ascii=False, indent=2))}</pre></td></tr>"
        )
    lines.append(
        "</table><p>Raw device timings, transforms, camera errors and per-window evidence: <a href='matrix.json'>matrix.json</a>.</p>"
    )
    lines.append(
        "<h2>Matched inference comparisons</h2><table><tr><th>Case / baseline</th><th>Status</th><th>Ours ms</th><th>Baseline ms</th><th>Speedup</th></tr>"
    )
    for name, value in comparisons.items():
        formatted = [
            f"{value[key]:.3f}" if value.get(key) is not None else "—"
            for key in ("ours_p50_mean_ms", "reference_p50_mean_ms", "speedup")
        ]
        lines.append(
            f"<tr><td>{name}</td><td>{value['status']}</td>"
            + "".join(f"<td>{v}</td>" for v in formatted)
            + "</tr>"
        )
    lines.append("</table>")
    (report / "report.html").write_text("\n".join(lines), encoding="utf-8")
    Publisher(
        report,
        [
            join(root, "attempts", a.attempt, "report")
            for root in (a.owner_run, a.output_run)
        ],
        storage,
    ).close(timeout_seconds=300)
    print(
        json.dumps(
            {
                "status": status,
                "report": join(
                    a.owner_run, "attempts", a.attempt, "report/report.html"
                ),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("local", "attempt", "owner-run", "output-run"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--node-rank", type=int, required=True)
    p.add_argument("--nodes", type=int, default=8)
    p.add_argument("--timeout", type=int, default=86400)
    p.add_argument("--publish-only", action="store_true")
    main(p.parse_args())
