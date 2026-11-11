"""Prepare/render the fixed paper suite and collect protocol-checked comparisons."""

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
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


def collect(suite, seeds, output, roots, destinations, backend, measurement_id=None):
    from compare_reconstruction import compare, render_html

    storage = Storage(backend)
    output = Path(output)
    documents, limits, pending = {}, {}, []
    for phase in phases(seeds):
        run = f"measure_paper_v18_{phase}_{measurement_id or suite}"
        found = []
        for root in roots:
            uri = join(root, run)
            # A missing run is pending; permission/transport failures remain errors.
            if storage.object_size(join(uri, "rank_status.json")) is None:
                continue
            status = json.loads(storage.read_control(join(uri, "rank_status.json")))
            if status.get("status") not in ("complete", "capacity_limited"):
                continue
            name = (
                "capacity_limit.json"
                if status["status"] == "capacity_limited"
                else "measurement.json"
            )
            found.append(json.loads(storage.read_control(join(uri, name))))
        if not found:
            pending.append(phase)
            continue
        if len(found) != 2 or found[0] != found[1]:
            raise ValueError(
                f"Paper measurement does not have two identical published copies: {phase}"
            )
        doc = found[0]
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
            tables[f"native_{name}"] = compare(selected, base)
    for seed in SEEDS[:seeds]:
        keys = [f"control_{arm}_s{seed}" for arm in ARMS]
        if all(k in documents for k in keys):
            tables[f"attribution_s{seed}"] = compare(
                {k: documents[k] for k in keys}, keys[0]
            )
    for key, table in tables.items():
        atomic_json(output / key / "comparison.json", table)
        (output / key / "report.html").write_text(render_html(table), encoding="utf-8")
    manifest = {
        "schema": "fvtr-paper-suite-v18",
        "suite": suite,
        "status": "complete" if not pending else "partial",
        "completed_measurements": list(documents),
        "capacity_limited": list(limits),
        "pending": pending,
        "tables": list(tables),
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
        "<p>所有可比表必须通过窗口、硬件、精度和输出范围一致性检查。深度、RGB/GT、NPZ 和预测/GT 点云保存在各测量 run 的 samples 中；逐窗口结果在 evaluations 中。</p>"
        f"<ul>{links}</ul><p>待完成：{', '.join(pending) or '无'}</p>"
        f"<p>原版 Ω 容量不足（不是零分或推算时延）：{', '.join(limits) or '无记录'}</p>"
        "<p>主实验 Scene Token/High-Res Memory 的因果消融、DA3 与外部官方 benchmark 尚未由本套实验完成。</p>",
        encoding="utf-8",
    )
    Publisher(output, destinations, storage).publish()
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "render", "prepare", "parent", "collect"))
    p.add_argument("--phase")
    p.add_argument("--output")
    p.add_argument("--cache")
    p.add_argument("--owner")
    p.add_argument("--platform-output")
    p.add_argument("--suite")
    p.add_argument("--measurement-id")
    p.add_argument("--seeds", type=int, choices=(1, 2), default=2)
    p.add_argument("--backend", default="auto")
    p.add_argument("--root", action="append", default=[])
    p.add_argument("--destination", action="append", default=[])
    a = p.parse_args()
    if a.action == "plan":
        print("\n".join(phases(a.seeds)))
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
        print(
            json.dumps(
                collect(
                    a.suite,
                    a.seeds,
                    a.output,
                    a.root,
                    a.destination,
                    a.backend,
                    measurement_id=a.measurement_id,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
