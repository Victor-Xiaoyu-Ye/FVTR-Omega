"""Prepare/render the fixed paper suite and collect protocol-checked comparisons."""

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from paper_collection import distinct_roots, inspect_measurement, synchronized_collect
from paper_plan import launch_phases

from fvtr.experiments.paper_v18 import (
    ARMS,
    PARENTS,
    SEEDS,
    config,
    phases,
    subset_measurement,
)
from fvtr.io.artifacts import Publisher, atomic_json
from fvtr.io.paper_inputs import stage_inputs
from fvtr.io.storage import Storage, join


def history(storage, roots, output, destinations, *, pin=None):
    from paper_history import reuse_dino

    distinct_roots(roots)
    distinct_roots(destinations)
    phase = pin["phase"] if pin is not None else "control_dino_native_s3407"
    return reuse_dino(
        storage,
        roots[0],
        Path(output) / "history" / phase,
        [join(root, "history", phase) for root in destinations],
        pin=pin,
    )


def collect(
    suite,
    seeds,
    output,
    roots,
    destinations,
    backend,
    measurement_id=None,
    required_phase=None,
    plan="full",
    reuse_pool4=False,
):
    from paper_comparison import compare_for_suite, render_html
    from paper_history import followup_pins

    storage = Storage(backend)
    output = Path(output)
    distinct_roots(roots)
    distinct_roots(destinations)
    launch_phases(seeds, plan)
    if reuse_pool4 and (plan != "controls_followup" or seeds != 1):
        raise ValueError("Pool4 history requires the single-seed controls followup")
    if required_phase is not None and required_phase not in phases(seeds):
        raise ValueError(f"Unknown required paper phase: {required_phase}")
    documents, limits, pending = {}, {}, []
    checks = {}
    reused = {}
    if plan == "controls_followup":
        for phase, pin in followup_pins(suite, reuse_pool4).items():
            reused[phase] = history(storage, roots, output, destinations, pin=pin)
    for phase in phases(seeds):
        run = f"measure_paper_v18_{phase}_{measurement_id or suite}"
        if phase in reused:
            doc, evidence = reused[phase]
        else:
            doc, evidence = inspect_measurement(storage, roots, run)
        checks[phase] = evidence
        atomic_json(output / "collection_status.json", checks)
        if doc is None:
            # A previous allocation's OUTPUT_URL need not contain historical
            # phases. They stay unverified and OUT of comparison tables. Actual
            # conflicts, access errors, and missing current results still fail.
            if (
                evidence["status"] == "conflicting_copies"
                or phase == required_phase
                or (required_phase is None and evidence["available_copies"])
            ):
                raise ValueError(
                    "Paper measurement does not have two identical published copies: "
                    f"{phase}; evidence={json.dumps(evidence, sort_keys=True)}"
                )
            pending.append(phase)
            continue
        atomic_json(output / "measurements" / f"{phase}.json", doc)
        (limits if doc["status"] == "capacity_limited" else documents)[phase] = doc
    tables = {}
    for views in (1, 2, 4, 8):
        name = f"{views}v"
        keys = [f"omega_{name}", "native_joint4", "native_joint8"]
        selected = {
            k: subset_measurement(documents[k], name) for k in keys if k in documents
        }
        if len(selected) >= 2:
            base = keys[0] if keys[0] in selected else next(iter(selected))
            tables[f"native_{name}"] = compare_for_suite(selected, base)
    for seed in SEEDS[:seeds]:
        keys = [f"control_{arm}_s{seed}" for arm in ARMS]
        selected = {k: documents[k] for k in keys if k in documents}
        if keys[0] in selected and len(selected) >= 2:
            tables[f"attribution_s{seed}"] = compare_for_suite(selected, keys[0])
    for key, table in tables.items():
        atomic_json(output / key / "comparison.json", table)
        (output / key / "report.html").write_text(render_html(table), encoding="utf-8")
    manifest = {
        "schema": "fvtr-paper-suite-v18",
        "suite": suite,
        "plan": plan,
        "seeds": list(SEEDS[:seeds]),
        "reused_measurements": list(reused),
        "status": "complete" if not pending else "partial",
        "completed_measurements": list(documents),
        "capacity_limited": list(limits),
        "pending": pending,
        "pending_publication": [
            phase
            for phase, row in checks.items()
            if row["status"] == "pending_publication"
        ],
        "publication_checks": checks,
        "tables": list(tables),
        "pending_timing_comparisons": [
            key
            for key, table in tables.items()
            if table.get("timing_status") == "incompatible_hardware"
        ],
        "comparison_status": (
            "timing_pending"
            if any(
                table.get("timing_status") == "incompatible_hardware"
                for table in tables.values()
            )
            else "compatible_available_tables"
        ),
        "limits": {k: v["errors"] for k, v in limits.items()},
        "interpretation": "Native ScanNet++ and low-resolution DL3DV are separate tables. "
        "Immediate-off tests and curriculum improvements are not module attribution. "
        "SP=1 replica timing is not multi-device scene speedup.",
    }
    atomic_json(output / "suite.json", manifest)
    links = "".join(
        f'<li><a href="{name}/report.html">{name}</a></li>' for name in tables
    )
    (output / "report.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Paper evidence v18</title>'
        "<style>body{font:17px system-ui;max-width:1100px;margin:40px auto;line-height:1.6}</style>"
        "<h1>论文补充实验 v18</h1><p>原生 ScanNet++ 精度与速度对照；DL3DV 编码器与压缩归因。</p>"
        "<p>质量表核对窗口、软件、精度和输出范围；设备型号不同会明确标记时延比较待补，不生成跨硬件加速比。深度、RGB/GT、NPZ 和预测/GT 点云保存在各测量 run 的 samples 中；逐窗口结果在 evaluations 中。</p>"
        f"<ul>{links}</ul><p>待完成或补齐独立副本：{', '.join(pending) or '无'}</p>"
        "<p>历史阶段仅一份副本时不进入对比表；逐目标状态见 collection_status.json。"
        "本次阶段仍须全 rank 双写验收，两个已有副本冲突仍会报错。</p>"
        f"<p>复用历史测量：{', '.join(reused) or '无'}；history目录保留原文档SHA、时间和完成证据。"
        "复用不是本次作业重新计时；速度比较仍须设备与协议匹配，质量比较保留各模型设备来源。单seed不宣称统计稳定性。</p>"
        f"<p>原版 Ω 容量不足（不是零分或推算时延）：{', '.join(limits) or '无记录'}</p>"
        "<p>主实验 Scene Token/High-Res Memory 的因果消融、DA3 与外部官方 benchmark 尚未由本套实验完成。</p>",
        encoding="utf-8",
    )
    Publisher(output, destinations, storage).publish()
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=("plan", "render", "prepare", "parent", "collect", "history")
    )
    p.add_argument("--phase")
    p.add_argument("--output")
    p.add_argument("--cache")
    p.add_argument("--owner")
    p.add_argument("--platform-output")
    p.add_argument("--suite")
    p.add_argument("--measurement-id")
    p.add_argument("--seeds", type=int, choices=(1, 2), default=1)
    p.add_argument("--plan", choices=("full", "controls_followup"), default="full")
    p.add_argument("--reuse-pool4", action="store_true")
    p.add_argument("--backend", default="auto")
    p.add_argument("--root", action="append", default=[])
    p.add_argument("--destination", action="append", default=[])
    p.add_argument("--node-rank", type=int)
    p.add_argument("--nodes", type=int)
    p.add_argument("--world", type=int)
    p.add_argument("--attempt-id")
    p.add_argument("--sync-local")
    p.add_argument("--timeout", type=float, default=7200)
    a = p.parse_args()
    if a.action == "plan":
        print("\n".join(launch_phases(a.seeds, a.plan)))
    elif a.action == "render":
        cfg = config(PROJECT, a.phase)
        text = os.path.expandvars(yaml.safe_dump(cfg, sort_keys=False))
        if "${" in text:
            raise ValueError("Unresolved paper configuration environment variable")
        path = Path(a.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    elif a.action == "prepare":
        kinds = ("dl3dv",) if a.phase.startswith("control_") else ("four", "eight")
        for kind in kinds:
            print(
                json.dumps(
                    stage_inputs(kind, a.cache, a.owner, a.platform_output, a.backend)
                ),
                flush=True,
            )
    elif a.action == "parent":
        print(" ".join(str(v) for v in PARENTS[a.phase.removeprefix("native_")]))
    else:

        def action():
            if a.action == "history":
                if a.plan != "controls_followup" or a.seeds != 1:
                    raise ValueError(
                        "History import is only for the single-seed followup"
                    )
                from paper_history import followup_pins

                proofs = {}
                for phase, pin in followup_pins(a.suite, a.reuse_pool4).items():
                    _, proofs[phase] = history(
                        Storage(a.backend), a.root, a.output, a.destination, pin=pin
                    )
                return {"status": "complete", "reused_measurements": proofs}
            return collect(
                a.suite,
                a.seeds,
                a.output,
                a.root,
                a.destination,
                a.backend,
                measurement_id=a.measurement_id,
                required_phase=a.phase,
                plan=a.plan,
                reuse_pool4=a.reuse_pool4,
            )

        if a.node_rank is not None:
            if not all((a.phase, a.attempt_id, a.sync_local, a.nodes, a.world)):
                p.error("Synchronized collection requires phase/attempt/topology/local")
            result = synchronized_collect(
                action,
                Storage(a.backend),
                a.destination,
                a.sync_local,
                {
                    "suite": a.suite,
                    "measurement_id": a.measurement_id or a.suite,
                    "phase": a.phase,
                    "attempt": a.attempt_id,
                },
                a.node_rank,
                a.nodes,
                a.world,
                a.timeout,
            )
        else:
            result = action()
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
