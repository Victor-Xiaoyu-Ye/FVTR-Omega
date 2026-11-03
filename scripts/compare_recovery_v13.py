"""Publish paired quality, skip-off previews and independent inference evidence."""

import argparse
import base64
import hashlib
import html
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import Publisher, atomic_json
from fvtr.io.storage import Storage
from fvtr.training.mvs_report import _read
from fvtr.training.recovery_comparison import (
    ARMS,
    METRICS,
    compare,
    attach_measurements,
)


def locations(items):
    result = {}
    for item in items:
        arm, root = item.split("=", 1)
        if arm not in ARMS or not root:
            raise ValueError("Unknown arm or empty root")
        result.setdefault(arm, []).append(root)
    return result


def build(storage, roots, measurement_roots, out):
    documents, measurements = {}, {}
    for arm, destinations in roots.items():

        def read(name):
            return json.loads(_read(storage, destinations, name, control=True))

        run, pointer = read("run.json"), read("final.json")
        digest = hashlib.sha256(
            json.dumps(run["contract"], sort_keys=True).encode()
        ).hexdigest()
        if (
            run["contract_sha256"] != digest
            or pointer["contract_sha256"] != digest
            or pointer["step"] != 1000
        ):
            raise ValueError("Contract/final checkpoint identity differs")
        documents[arm] = dict(
            run=run,
            pointer=pointer,
            metrics=[
                json.loads(x)
                for x in _read(
                    storage, destinations, "metrics.jsonl", control=True
                ).splitlines()
                if x.strip()
            ],
            windows={
                phase: read(f"evaluations/{label}all_step_00001000.json")
                for phase, label in [("val", ""), ("val_1v", "1v/")]
            },
        )
    for arm, destinations in measurement_roots.items():
        measurements[arm] = json.loads(
            _read(storage, destinations, "measurement.json", control=True)
        )
    result = compare(documents)
    attach_measurements(result, documents, measurements)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / "comparison.json", result)
    table, cases = [], []
    for arm in ARMS:
        doc, row = documents[arm], result["arms"][arm]
        (out / f"{arm}.html").write_bytes(
            _read(storage, roots[arm], "review/report.html")
        )
        atomic_json(out / f"{arm}_windows.json", doc["windows"])
        if arm in measurements:
            atomic_json(out / f"{arm}_measurement.json", measurements[arm])
        final = row["evaluations"]["val"]["1000"]
        table.append(
            f'<tr><td><a href="{arm}.html">{arm}（深度与交互点云）</a></td>'
            + "".join(f"<td>{final[k]:.5f}</td>" for k in METRICS)
            + "</tr>"
        )
        world = doc["run"]["contract"]["world_size"]
        for sample in doc["windows"]["val"]["samples"]:
            if "refinement" not in sample:
                continue
            index = sample["sample_index"]
            rank = index % world
            prefix = "" if rank == 0 else f"workers/rank{rank}/"
            images, metadata = [], []
            for label in ("", "skip_off/"):
                folder = f"{prefix}samples/{label}step_00001000/sample_{index:06d}"
                meta = json.loads(
                    _read(storage, roots[arm], folder + "/sample.json", control=True)
                )
                if (
                    meta["scene_id"] != sample["scene_id"]
                    or meta["frame_ids"] != sample["frame_ids"]
                    or meta["step"] != 1000
                    or meta["sample_index"] != index
                ):
                    raise ValueError("Preview/window identity mismatch")
                metadata.append(meta)
                image = _read(storage, roots[arm], folder + "/comparison.png")
                if not image.startswith(b"\x89PNG\r\n\x1a\n"):
                    raise ValueError("Invalid preview PNG")
                images.append(
                    "data:image/png;base64," + base64.b64encode(image).decode()
                )
                if label:
                    (out / f"{arm}_{index}_skip_off.ply").write_bytes(
                        _read(storage, roots[arm], folder + "/predicted_scene.ply")
                    )
            for key in ("reference_index", "depth_color_range", "network_resolution"):
                if metadata[0][key] != metadata[1][key]:
                    raise ValueError("Counterfactual color, grid or reference differs")
            diag = sample["refinement"]
            text = html.escape(
                json.dumps(
                    dict(on=sample["metrics"], **diag), ensure_ascii=False, indent=2
                )
            )
            cases.append(
                f"<details><summary>{arm} · 窗口 {index} · {html.escape(sample['scene_id'])}</summary>"
                f"<p>每行依次 RGB / GT / 预测 / 误差；上：开启旁路，下：同权重关闭旁路。GT颜色范围一致。</p>"
                + "".join(
                    f'<img src="{image}" alt="固定窗口深度比较">' for image in images
                )
                + f'<a href="{arm}_{index}_skip_off.ply">下载关闭旁路点云</a><pre>{text}</pre></details>'
            )
    settings = documents["late"]["run"]["contract"]
    shared = dict(
        resolution=settings.get("resolution"),
        views=settings.get("views"),
        source_sha=settings["initialization"]["source_pointer"]["sha256"],
        model=settings["model"],
        train=settings["train"],
        evaluation=settings["evaluation"],
    )
    inference = {a: result["arms"][a]["inference"] for a in ARMS}
    content = """<!doctype html><meta charset="utf-8"><title>FVTR Recovery v13</title>
<style>body{font:16px system-ui;max-width:1400px;margin:36px auto;padding:0 24px;color:#183047}table{border-collapse:collapse;width:100%}td,th{padding:12px;border-bottom:1px solid #ddd}a{color:#087e8b}img{width:100%;display:block;margin:12px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f6f8;padding:18px}summary{cursor:pointer;font-size:20px;padding:18px}details{border:1px solid #ddd;margin:16px 0}</style>
<h1>v13 · S2/S3 融合位置对照</h1><p>相同父权重、数据与1000步预算；late末端残差 / pyramid分层融合。各新增432,128参数，没有增加全局token。点击实验名查看训练前后GT、深度及交互点云。</p>"""
    content += (
        "<table><tr><th>实验</th>"
        + "".join(f"<th>{k}</th>" for k in METRICS)
        + "</tr>"
        + "".join(table)
        + "</table>"
    )
    for title, value in [
        ("固定设置（两臂仅placement不同）", shared),
        ("独立推理计时", inference),
        ("48窗口配对统计", result["paired"]),
    ]:
        content += f"<details><summary>{title}</summary><pre>{html.escape(json.dumps(value, ensure_ascii=False, indent=2))}</pre></details>"
    content += (
        "<h2>六个固定窗口：旁路实际贡献</h2><p>这是同权重的counterfactual；不能当作独立训练对照。定量统计与六案例诊断分开。</p>"
        + "".join(cases)
    )
    content += (
        "<p>"
        + html.escape(result["interpretation"])
        + "</p><p>后续：高分辨率4→8→16帧、SP正确性与容量验证；本报告不自动选胜者、不自动启用多帧。encoder/token归因和Ω/DA3同协议对照仍需补齐。</p>"
    )
    (out / "report.html").write_text(content, encoding="utf-8")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", action="append", required=True)
    p.add_argument("--measurement", action="append", default=[])
    p.add_argument("--output", required=True)
    p.add_argument("--publish-root", action="append", default=[])
    p.add_argument("--backend", default="auto")
    args = p.parse_args()
    storage = Storage(args.backend)
    build(storage, locations(args.arm), locations(args.measurement), args.output)
    if args.publish_root:
        if len(set(args.publish_root)) != 2:
            raise ValueError("Comparison requires two publication destinations")
        Publisher(args.output, args.publish_root, storage).close(timeout_seconds=1800)
    print(f"Recovery comparison saved: {Path(args.output) / 'report.html'}")


if __name__ == "__main__":
    main()
