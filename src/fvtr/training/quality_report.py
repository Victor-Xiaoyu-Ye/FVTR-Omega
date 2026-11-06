"""Summarize the quality curriculum without conflating different view protocols."""

import html
import json
import math
from pathlib import Path
import statistics

from fvtr.io.artifacts import atomic_json
from fvtr.io.storage import join

METRICS = (
    "depth_absrel",
    "depth_delta1",
    "depth_edge_absrel",
    "camera_relative_rotation_deg",
    "scene_point_l1",
    "surface_normal_loss",
)


def read_json(storage, roots, relative):
    errors = []
    for root in roots:
        try:
            return json.loads(storage.read_control(join(root, relative)))
        except Exception as exc:
            errors.append(str(exc))
    raise IOError(f"Missing quality campaign artifact {relative}: {errors}")


def measurement_summary(document, checkpoint, window_hashes):
    if (
        document.get("status") != "complete"
        or document["model_identity"]["sha256"] != checkpoint
    ):
        raise ValueError("Timing does not describe the completed quality checkpoint")
    world = document["environment"]["world_size"]
    ranks = document["all_ranks"]
    if sorted(r["environment"]["rank"] for r in ranks) != list(range(world)):
        raise ValueError("Timing has incomplete ranks")
    values = {}
    for rank in ranks:
        if sorted((r["protocol"], r["sample_index"]) for r in rank["timing"]) != sorted(
            (p, i) for p in window_hashes for i in (0, 23, 47)
        ):
            raise ValueError("Expected three fixed timing windows on every rank")
        for row in rank["timing"]:
            if (
                row["window_sha256"] != window_hashes[row["protocol"]]
                or row["output_tasks"] != "depth_camera_points"
            ):
                raise ValueError("Timing windows/tasks differ from quality evaluation")
            if any(
                not math.isfinite(row["warm_seconds"][k]) or row["warm_seconds"][k] <= 0
                for k in ("p50", "p90")
            ):
                raise ValueError("Invalid inference latency")
            values.setdefault(row["protocol"], []).append(row)
    return {
        p: dict(
            median_rank_window_p50_ms=1000
            * statistics.median(r["warm_seconds"]["p50"] for r in rows),
            median_rank_window_p90_ms=1000
            * statistics.median(r["warm_seconds"]["p90"] for r in rows),
            rank_windows=len(rows),
        )
        for p, rows in values.items()
    }


def build_campaign(storage, run_bases, campaign, output, measurement_id=None):
    stages, rows, original_pin, previous = {}, [], None, None
    for phase, steps in (("warm4", 200), ("joint4", 1800), ("joint8", 2000)):
        name = f"scannetpp_quality_v16_{phase}_{campaign}"
        roots = [join(base, name) for base in run_bases]
        summary = read_json(storage, roots, "review/summary.json")
        checkpoint = read_json(storage, roots, "final.json")
        if summary["final_step"] != steps or checkpoint["step"] != steps:
            raise ValueError("Campaign stage is not complete")
        if (
            previous
            and summary["initialization"]["source_pointer"]["sha256"] != previous
        ):
            raise ValueError("Campaign stages did not inherit the previous final model")
        previous = checkpoint["sha256"]
        evaluation = summary["evaluation"]
        pins = evaluation["expected_data"]
        primary = f"{summary['data']['views']}v"
        hashes = {primary: pins["window_sha256"]}
        hashes.update(
            {
                s["name"]: sha
                for s, sha in zip(
                    evaluation["additional"], pins["additional_window_sha256"]
                )
            }
        )
        four_pin = (pins["manifest_sha256"], hashes["4v"])
        if phase == "joint8":
            four_pin = (pins["additional_manifest_sha256"][0], hashes["4v"])
        if original_pin is not None and original_pin != four_pin:
            raise ValueError("Four-view comparison changed its scene/frame cohort")
        original_pin = four_pin
        four_rows = (
            summary["evaluations"]
            if primary == "4v"
            else [r for r in summary["extra_evaluations"] if r["phase"] == "val_4v"]
        )
        if phase == "warm4":
            rows.append(dict(label="v14 parent / v16 step0", metrics=four_rows[0]))
        rows.append(dict(label=phase + " final · fixed 4v", metrics=four_rows[-1]))
        stage = dict(
            run_name=name,
            roots=roots,
            checkpoint=checkpoint,
            summary=summary,
            inference={"status": "not_measured"},
        )
        if measurement_id and phase != "warm4":
            mname = f"measure_quality_v16_{phase}_{measurement_id}"
            timing = read_json(
                storage, [join(base, mname) for base in run_bases], "measurement.json"
            )
            stage["inference"] = dict(
                status="measured",
                run_name=mname,
                protocols=measurement_summary(timing, checkpoint["sha256"], hashes),
                environment=timing["environment"],
            )
        stages[phase] = stage
    result = dict(
        schema="fvtr-quality-campaign-v1",
        campaign_id=campaign,
        stages=stages,
        fixed_four_view=rows,
        eight_view_before_after=[
            stages["joint8"]["summary"]["evaluations"][i] for i in (0, -1)
        ],
        interpretation="Sequential curriculum, not independent ablations. Four-view rows share the old fixed cohort. Eight-view before/after share a different fixed cohort; do not compare their scalar means as a pure view-count effect. Single seed; no SOTA claim. DI is training throughput, not inference latency.",
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "summary.json", result)

    def table(records):
        body = []
        for row in records:
            values = [
                f"{row['metrics'][m]:.5f}" if m in row["metrics"] else "—"
                for m in METRICS
            ]
            body.append(
                "<tr><td>"
                + html.escape(row["label"])
                + "</td>"
                + "".join(f"<td>{v}</td>" for v in values)
                + "</tr>"
            )
        return (
            "<table><tr><th>阶段</th>"
            + "".join(f"<th>{m}</th>" for m in METRICS)
            + "</tr>"
            + "".join(body)
            + "</table>"
        )

    text = """<!doctype html><meta charset="utf-8"><title>FVTR v16 quality curriculum</title>
<style>body{font:16px system-ui;background:#f4f7fa;color:#172b3a;margin:36px;max-width:1400px}table{border-collapse:collapse;background:white;width:100%}td,th{padding:12px;border:1px solid #d9e1e6;text-align:left}pre{white-space:pre-wrap;background:white;padding:20px}h1,h2{color:#174b60}</style>"""
    text += "<h1>4 帧质量增强 → 8 帧联合训练</h1><p>原生 1168×1752；网络 1216×1792；SP=1；Ω24组。200步恢复热身＋1800步4帧联合＋2000步8帧联合。</p>"
    text += "<h2>相同固定 4 帧窗口</h2>" + table(rows)
    text += "<h2>相同固定 8 帧窗口：训练前后</h2>" + table(
        [
            dict(label=label, metrics=r)
            for label, r in zip(
                ("joint4 权重，8帧输入", "joint8 final，8帧输入"),
                result["eight_view_before_after"],
            )
        ]
    )
    text += "<p>两张表的窗口集合不同。阶段为顺序训练，增益不能单独归因于新模块、loss或加帧；组件消融另做。每阶段 review/report.html 提供 RGB、GT、深度和可旋转点云。</p>"
    text += (
        "<h2>独立推理测量</h2><pre>"
        + html.escape(
            json.dumps(
                {k: v["inference"] for k, v in stages.items()},
                ensure_ascii=False,
                indent=2,
            )
        )
        + "</pre>"
    )
    (output / "report.html").write_text(text, encoding="utf-8")
    return result
