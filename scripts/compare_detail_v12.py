"""Compare four controlled detail runs, rejecting mismatched data or budgets."""

import argparse
import copy
import hashlib
import html
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import Publisher, atomic_json
from fvtr.io.storage import Storage
from fvtr.training.mvs_report import _read

ARMS = ("control", "loss", "skip", "combined")
METRICS = (
    "depth_absrel",
    "depth_delta1",
    "depth_edge_absrel",
    "depth_log_gradient_mae",
    "camera_relative_rotation_deg",
    "scene_point_l1",
)


def common_contract(contract):
    result = copy.deepcopy(contract)
    result["model"].pop("depth_skip", None)
    result["train"]["loss_weights"].pop("detail", None)
    result["train"]["parameter_groups"] = [
        x for x in result["train"]["parameter_groups"] if x["name"] != "detail_skip"
    ]
    # The source is identical; only the explicit new-module initialization differs.
    result["initialization"] = {
        "source_pointer": result["initialization"]["source_pointer"]
    }
    return result


def compare(documents):
    if set(documents) != set(ARMS):
        raise ValueError("All four arms are required for a controlled comparison")
    reference = common_contract(documents["control"]["run"]["contract"])
    result = {}
    for arm, document in documents.items():
        contract = document["run"]["contract"]
        if (
            contract["schema"] != "fvtr-training-v10"
            or common_contract(contract) != reference
        ):
            raise ValueError(f"Unmatched experiment contract: {arm}")
        if ("depth_skip" in contract["model"]) != (arm in ("skip", "combined")):
            raise ValueError("Wrong model arm")
        if ("detail" in contract["train"]["loss_weights"]) != (
            arm in ("loss", "combined")
        ):
            raise ValueError("Wrong loss arm")
        rows = document["metrics"]
        train = [r for r in rows if r.get("phase") == "train"]
        if [r["step"] for r in train] != list(range(1, 1001)):
            raise ValueError(f"Incomplete or duplicate training history: {arm}")
        final = {}
        for phase in ("val", "val_1v"):
            values = [r for r in rows if r.get("phase") == phase and r["step"] == 1000]
            if len(values) != 1:
                raise ValueError(f"Missing final validation: {arm}/{phase}")
            names = (
                METRICS
                if phase == "val"
                else tuple(k for k in METRICS if k != "camera_relative_rotation_deg")
            )
            if any(
                not isinstance(values[0].get(k), (int, float))
                or not math.isfinite(values[0][k])
                for k in names
            ):
                raise ValueError("Missing/nonfinite comparison metric")
            final[phase] = {k: values[0][k] for k in names}
        initial = [r for r in rows if r.get("phase") == "val" and r["step"] == 0]
        control_initial = [
            r
            for r in documents["control"]["metrics"]
            if r.get("phase") == "val" and r["step"] == 0
        ]
        if len(initial) != 1 or len(control_initial) != 1:
            raise ValueError("Initial validation required")
        if any(
            not math.isclose(
                initial[0][k], control_initial[0][k], rel_tol=1e-4, abs_tol=1e-6
            )
            for k in METRICS
        ):
            raise ValueError(f"Initial predictions differ: {arm}")
        seconds = sum(r["seconds"] for r in train)
        result[arm] = dict(
            final=final,
            training_seconds=seconds,
            DI_throughput=sum(r["DI_throughput"] * r["seconds"] for r in train)
            / seconds,
            peak_memory_gib=max(r["peak_memory_bytes"] for r in train) / 1024**3,
        )
    base = result["control"]["final"]["val"]
    for arm, row in result.items():
        final = row["final"]["val"]
        row["error_reduction_percent_vs_control"] = {
            k: 100 * (base[k] - final[k]) / base[k] if base[k] else None
            for k in METRICS
            if k != "depth_delta1"
        }
        row["delta1_percentage_points_vs_control"] = 100 * (
            final["depth_delta1"] - base["depth_delta1"]
        )
        # A research screening target, not an automatic claim of significance.
        row["detail_candidate"] = arm != "control" and (
            final["depth_edge_absrel"] <= 0.90 * base["depth_edge_absrel"]
            and final["depth_absrel"] <= 1.02 * base["depth_absrel"]
            and final["camera_relative_rotation_deg"]
            <= 1.05 * base["camera_relative_rotation_deg"]
            and final["scene_point_l1"] <= 1.05 * base["scene_point_l1"]
        )
    return dict(
        schema="fvtr-detail-comparison-v1",
        arms=result,
        interpretation="Matched final1000; DI is training throughput, not inference. Candidate thresholds are screening targets, not significance tests. Inspect fixed GT/depth/cloud previews before promotion.",
        followup=dict(
            views=[4, 8, 16],
            automatic=False,
            requires="Audited covisible multiframe windows, capacity gate, explicit selected source checkpoint; no repeated frames or resolution fallback.",
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--arm",
        action="append",
        required=True,
        help="name=run_root; repeat for mirrors",
    )
    p.add_argument("--output", required=True)
    p.add_argument("--publish-root", action="append", default=[])
    p.add_argument("--backend", default="auto")
    args = p.parse_args()
    roots = {}
    for item in args.arm:
        name, root = item.split("=", 1)
        if name not in ARMS or not root:
            p.error("Unknown arm or empty root")
        roots.setdefault(name, []).append(root)
    storage = Storage(args.backend)
    docs = {}
    for arm, locations in roots.items():
        run = json.loads(_read(storage, locations, "run.json", control=True))
        digest = hashlib.sha256(
            json.dumps(run["contract"], sort_keys=True).encode()
        ).hexdigest()
        if digest != run["contract_sha256"]:
            raise ValueError(f"Run contract checksum differs: {arm}")
        pointer = json.loads(_read(storage, locations, "final.json", control=True))
        if (
            pointer["step"] != 1000
            or pointer["contract_sha256"] != run["contract_sha256"]
        ):
            raise ValueError("Final checkpoint identity differs")
        docs[arm] = dict(
            run=run,
            metrics=[
                json.loads(x)
                for x in _read(
                    storage, locations, "metrics.jsonl", control=True
                ).splitlines()
                if x.strip()
            ],
        )
    result = compare(docs)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / "comparison.json", result)
    body = []
    for arm, row in result["arms"].items():
        # Reuse the self-contained GT/depth/interactive-cloud report for each arm.
        (out / f"{arm}.html").write_bytes(
            _read(storage, roots[arm], "review/report.html")
        )
        metrics = row["final"]["val"]
        body.append(
            f'<tr><td><a href="{arm}.html">{arm}</a></td>'
            + "".join(f"<td>{metrics[k]:.5f}</td>" for k in METRICS)
            + f"<td>{row['detail_candidate']}</td></tr>"
        )
    content = (
        '<!doctype html><meta charset="utf-8"><title>FVTR detail v12</title><style>body{font:16px system-ui;max-width:1250px;margin:40px auto;color:#183047}table{border-collapse:collapse;width:100%}td,th{padding:12px;border-bottom:1px solid #ddd}a{color:#087e8b}</style><h1>ScanNet++ 边缘细化对照</h1><p>同权重、同数据、同预算，各新增1000步。点击实验名查看固定GT、深度、误差与交互点云。</p><table><tr><th>实验</th>'
        + "".join(f"<th>{k}</th>" for k in METRICS)
        + "<th>候选达标</th></tr>"
        + "".join(body)
        + "</table><p>"
        + html.escape(result["interpretation"])
        + "</p><p>筛选目标：边缘误差下降≥10%，整体AbsRel退化≤2%，位姿/点误差退化≤5%。多帧4/8/16尚未自动启用。</p>"
    )
    (out / "report.html").write_text(content, encoding="utf-8")
    if args.publish_root:
        if len(set(args.publish_root)) != 2:
            raise ValueError("Comparison requires two publication destinations")
        Publisher(out, args.publish_root, storage).close(timeout_seconds=1800)
    print(f"Detail comparison saved: {out / 'report.html'}")


if __name__ == "__main__":
    main()
