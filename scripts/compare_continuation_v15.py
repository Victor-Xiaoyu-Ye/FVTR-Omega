"""Compare independent continuation with v13; all nodes verify dual publication."""

import argparse
import base64
import hashlib
import html
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.diagnostics.continuation_comparison import ARMS, METRICS, compare
from fvtr.io.artifacts import (
    Publisher,
    atomic_json,
    sha256,
    validate_checkpoint_pointer,
)
from fvtr.io.experiment import fingerprint, read_optional_json
from fvtr.io.storage import Storage, join
from fvtr.training.mvs_report import _read, build_report
from fvtr.training.refinement import consolidate_rows


def locations(items):
    roots = {}
    for item in items:
        arm, root = item.split("=", 1)
        if arm not in ARMS or not root:
            raise ValueError("Unknown continuation arm or empty root")
        roots.setdefault(arm, []).append(root)
    return roots


def load_document(storage, roots, arm):
    def read(name):
        return json.loads(_read(storage, roots, name, control=True))

    run, pointer = read("run.json"), read("final.json")
    contract = run["contract"]
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    if run["contract_sha256"] != digest:
        raise ValueError("Continuation contract digest differs")
    validate_checkpoint_pointer(pointer, digest)
    windows = {}
    for phase, prefix in (("val", ""), ("val_1v", "1v/")):
        if arm != "no_skip":
            windows[phase] = read(f"evaluations/{prefix}all_step_00001000.json")
            continue
        shards = []
        expected_sha = (
            contract["evaluation"]["window_sha256"]
            if phase == "val"
            else contract["evaluation"]["additional"][0]["window_sha256"]
        )
        for rank in range(contract["world_size"]):
            worker = f"workers/rank{rank}/" if rank else ""
            row = read(f"{worker}evaluations/{prefix}step_00001000.json")
            if (
                row["step"] != 1000
                or row["rank"] != rank
                or row["window_sha256"] != expected_sha
            ):
                raise ValueError("Continuation shard identity differs")
            shards.append(row["samples"])
        windows[phase] = {
            "step": 1000,
            "window_sha256": expected_sha,
            "samples": consolidate_rows(shards, 48),
        }
    return {
        "run": run,
        "pointer": pointer,
        "windows": windows,
        "metrics": [
            json.loads(line)
            for line in _read(
                storage, roots, "metrics.jsonl", control=True
            ).splitlines()
            if line.strip()
        ],
    }


def build(storage, roots, measurement_roots, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    docs = {arm: load_document(storage, roots[arm], arm) for arm in ARMS}
    measurements = {
        arm: json.loads(_read(storage, destinations, "measurement.json", control=True))
        for arm, destinations in measurement_roots.items()
    }
    result = compare(docs, measurements)
    atomic_json(output / "comparison.json", result)
    tables = []
    for phase in ("val", "val_1v"):
        names = [
            k for k in METRICS if phase == "val" or k != "camera_relative_rotation_deg"
        ]
        rows = []
        for arm in ARMS:
            row = result["arms"][arm]
            for step in ("0", "1000"):
                values = row["evaluations"][phase][step]
                rows.append(
                    f"<tr><td>{arm}</td><td>{step}</td>"
                    + "".join(f"<td>{values[k]:.6f}</td>" for k in names)
                    + "</tr>"
                )
        tables.append(
            f"<h2>{'双帧' if phase == 'val' else '单帧'} · 相同固定窗口</h2><table><tr><th>模型</th><th>step</th>"
            + "".join(f"<th>{name}</th>" for name in names)
            + "</tr>"
            + "".join(rows)
            + "</table>"
        )
    cost_rows, sources = [], []
    for arm in ARMS:
        row = result["arms"][arm]
        sources.append(
            f"<li>{arm}: {html.escape(json.dumps(row['scientific_source'], sort_keys=True))}</li>"
        )
        for protocol in ("1v", "2v"):
            timing = row["inference"].get("protocols", {}).get(protocol)
            p50 = f"{timing['median_of_rank_window_p50_ms']:.2f}" if timing else "未测"
            p90 = f"{timing['median_of_rank_window_p90_ms']:.2f}" if timing else "未测"
            cost_rows.append(
                f"<tr><td>{arm}</td><td>{protocol}</td><td>{p50}</td><td>{p90}</td><td>{row['DI_throughput']:.2f}</td><td>{row['peak_training_memory_gib']:.2f}</td><td>{row['new_training_images']}</td></tr>"
            )
        try:
            review = _read(storage, roots[arm], "review/report.html")
        except OSError:
            if arm != "no_skip":
                raise
            # Generate the new control review only after all timed models exit;
            # peers wait under the CPU keepalive until this whole stage publishes.
            directory = output.parent / (output.name + "_control_review")
            build_report(storage, roots[arm], directory, expected_dataset="scannetpp")
            publisher = Publisher(
                directory, [join(root, "review") for root in roots[arm]], storage
            )
            try:
                publisher.publish()
            finally:
                publisher.close()
            review = (directory / "report.html").read_bytes()
        (output / f"{arm}.html").write_bytes(review)
        atomic_json(output / f"{arm}_windows.json", docs[arm]["windows"])
        if arm in measurements:
            atomic_json(output / f"{arm}_measurement.json", measurements[arm])
    cases = []
    previews = docs["no_skip"]["run"]["contract"]["evaluation"][
        "preview_sample_indices"
    ]
    for index in previews:
        columns, metadata = [], []
        for arm in ARMS:
            sample = docs[arm]["windows"]["val"]["samples"][index]
            world = docs[arm]["run"]["contract"]["world_size"]
            rank = index % world
            prefix = f"workers/rank{rank}/" if rank else ""
            folder = f"{prefix}samples/step_00001000/sample_{index:06d}"
            meta = json.loads(
                _read(storage, roots[arm], folder + "/sample.json", control=True)
            )
            if (
                meta["step"] != 1000
                or meta["sample_index"] != index
                or any(meta[k] != sample[k] for k in ("scene_id", "frame_ids"))
            ):
                raise ValueError("Continuation preview identity differs")
            metadata.append(meta)
            data = base64.b64encode(
                _read(storage, roots[arm], folder + "/comparison.png")
            ).decode()
            columns.append(
                f'<figure><figcaption>{arm} · AbsRel {sample["metrics"]["depth_absrel"]:.5f}</figcaption><img src="data:image/png;base64,{data}"></figure>'
            )
        keys = ("scene_id", "frame_ids", "reference_index", "network_resolution")
        if any(any(row[k] != metadata[0][k] for k in keys) for row in metadata[1:]):
            raise ValueError("Continuation preview GT/geometry or color range differs")
        if any(
            len(row["depth_color_range"]) != 2
            or any(
                not math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-6)
                for a, b in zip(
                    row["depth_color_range"], metadata[0]["depth_color_range"]
                )
            )
            for row in metadata[1:]
        ):
            raise ValueError("Continuation preview GT color range differs")
        cases.append(
            f"<h3>窗口 {index} · {html.escape(metadata[0]['scene_id'])}</h3><div class=cases>"
            + "".join(columns)
            + "</div>"
        )
    checks = {
        k: result[k]
        for k in (
            "nominal_training_policy_match",
            "training_budget_match",
            "initial_evaluation_match",
            "scientific_source_match",
        )
    }
    page = """<!doctype html><html lang=zh-CN><meta charset=utf-8><title>无旁路继续训练对照 v15</title>
<style>body{font:16px system-ui;color:#162d40;margin:36px;max-width:1600px;background:#f6f8fa}table{border-collapse:collapse;background:white;width:100%;margin:20px 0}th,td{padding:10px;border:1px solid #d9e1e7;text-align:right}th:first-child,td:first-child{text-align:left}.note{padding:18px;background:#fff3d8}.cases{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}figure{margin:0;background:white;padding:10px}img{width:100%}a{color:#086eaa}pre{white-space:pre-wrap}</style>
<h1>继续训练本身带来了多少收益？</h1><p>共同父权重：v12 control final1000；原生1168×1752，补边1216×1792；双帧、SP1；相同数据seed/LR/loss/1000步预算。比较无旁路与已完成的Late/Pyramid。</p>"""
    page += (
        "<div class=note><b>比较边界</b><pre>"
        + html.escape(json.dumps(checks, indent=2))
        + "</pre><p>科学源码指纹差异如实保留。名义训练策略匹配不等于逐文件运行代码完全一致；初始分数或训练world不同会单独标示。单种子对照不自动晋级模型，也不能据此宣称SOTA。</p></div>"
    )
    page += (
        "".join(tables)
        + "<h2>同批设备重新计时</h2><p>P50/P90是各rank/窗口计时的中位数，单位ms；DI单位tokens/s/npu，属于训练吞吐。</p><table><tr><th>模型</th><th>帧数</th><th>P50</th><th>P90</th><th>DI</th><th>训练峰值GiB</th><th>新训练图像数</th></tr>"
        + "".join(cost_rows)
        + "</table>"
    )
    page += (
        "<h2>完整深度与交互点云</h2><p>"
        + " · ".join(f'<a href="{arm}.html">{arm}：step0→final与GT</a>' for arm in ARMS)
        + "</p>"
        + "".join(cases)
    )
    page += (
        "<h2>源码记录</h2><ul>"
        + "".join(sources)
        + "</ul><p>全部逐窗口配对差值和无效边缘null保留在comparison.json；主表边缘指标按有效边缘像素加权，配对均值按窗口等权。</p></html>"
    )
    (output / "report.html").write_text(page, encoding="utf-8")
    return result


def publish_marker(storage, roots, output, value):
    path = Path(output) / "comparison_ready.json"
    atomic_json(path, value)
    errors = []
    for root in roots:
        try:
            storage.copy(str(path), join(root, path.name))
            if json.loads(storage.read_control(join(root, path.name))) != value:
                raise OSError("Comparison marker readback differs")
        except Exception as exc:  # noqa: BLE001 - attempt both publication destinations.
            errors.append({"root": root, "error": str(exc)})
    if errors:
        raise OSError(f"Comparison marker double publication failed: {errors}")


def wait_for_report(storage, roots, identity, timeout):
    deadline = time.monotonic() + timeout
    while True:
        markers = [
            read_optional_json(storage, root, "comparison_ready.json") for root in roots
        ]
        matching = [m for m in markers if m and m.get("request_sha256") == identity]
        if any(m.get("status") == "failed" for m in matching):
            raise RuntimeError(f"Comparison leader failed: {matching}")
        if (
            len(matching) == 2
            and matching[0] == matching[1]
            and matching[0].get("status") == "complete"
        ):
            for root in roots:
                if (
                    storage.checksum(join(root, "comparison.json"))["sha256"]
                    != matching[0]["sha256"]
                ):
                    raise ValueError("Published comparison checksum differs")
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(
                "Waiting for complete dual-published comparison timed out"
            )
        time.sleep(min(5, max(0, deadline - time.monotonic())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", action="append", required=True)
    parser.add_argument("--measurement", action="append", default=[])
    parser.add_argument("--output", required=True)
    parser.add_argument("--publish-root", action="append", required=True)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--attempt-id", default="initial")
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--backend", default="auto")
    args = parser.parse_args()
    if len(set(args.publish_root)) != 2 or args.node_rank < 0 or args.timeout <= 0:
        parser.error("Require two distinct destinations, a valid node and timeout")
    roots, measurements = locations(args.arm), locations(args.measurement)
    identity = fingerprint(
        {"arms": roots, "measurements": measurements, "attempt_id": args.attempt_id}
    )
    storage = Storage(args.backend)
    if args.node_rank:
        wait_for_report(storage, args.publish_root, identity, args.timeout)
        print("Continuation comparison verified at both destinations", flush=True)
        return
    try:
        build(storage, roots, measurements, args.output)
        publisher = Publisher(Path(args.output), args.publish_root, storage)
        try:
            publisher.publish()
        finally:
            publisher.close()
        publish_marker(
            storage,
            args.publish_root,
            args.output,
            {
                "status": "complete",
                "request_sha256": identity,
                "sha256": sha256(Path(args.output) / "comparison.json"),
            },
        )
    except Exception as exc:
        try:
            publish_marker(
                storage,
                args.publish_root,
                args.output,
                {"status": "failed", "request_sha256": identity, "error": str(exc)},
            )
        except Exception as publication_error:  # noqa: BLE001 - preserve the primary failure.
            print(
                f"Comparison failure broadcast also failed: {publication_error}",
                flush=True,
            )
        raise


if __name__ == "__main__":
    main()
