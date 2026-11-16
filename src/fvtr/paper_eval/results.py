"""Validate coverage before reducing a matrix cell; no missing samples as zeros."""

import json
import math
import statistics
from pathlib import Path

from fvtr.io.artifacts import Publisher, atomic_json
from fvtr.paper_eval.study import CHECKPOINT_SHA, input_spec


def validate_finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite result value")
    if isinstance(value, dict):
        for item in value.values():
            validate_finite(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            validate_finite(item)


def comparison(ours, reference):
    """Only same-node, same-window and same-environment timings form a speedup."""
    if ours["status"] != "complete" or reference["status"] != "complete":
        return {
            "status": "unavailable",
            "reason": "one or both cells incomplete/capacity limited",
        }
    a, b = ours["replicas"], reference["replicas"]
    for rows in (a, b):
        if len(rows) != 8 or sorted(r.get("replica") for r in rows) != list(range(8)):
            raise ValueError("Comparison requires all eight distinct replicas")
    a, b = (sorted(rows, key=lambda r: r["replica"]) for rows in (a, b))
    for left, right in zip(a, b):
        if left["views"] != right["views"] or left["content_hw"] != right["content_hw"]:
            raise ValueError(
                "Cannot compare different reconstruction resolution/view protocols"
            )
        if left["window_sha256"] != right["window_sha256"] or [
            (r["sample_index"], r["scene_id"], r["frame_ids"]) for r in left["rows"]
        ] != [
            (r["sample_index"], r["scene_id"], r["frame_ids"]) for r in right["rows"]
        ]:
            raise ValueError("Cannot compare different reconstruction windows")
    same_hardware = all(
        left["environment"] == right["environment"] for left, right in zip(a, b)
    )
    result = {
        "status": "matched" if same_hardware else "quality_only_hardware_differs",
        "ours_quality": ours["quality"],
        "reference_quality": reference["quality"],
        "speedup": None,
    }
    if same_hardware:
        for cell in (ours, reference):
            timings = cell["timing"]
            if len(timings) != 8 or sorted(t.get("replica") for t in timings) != list(
                range(8)
            ):
                raise ValueError("Comparison requires eight matched device timings")
            if any(
                type(t["warm_seconds"]["p50"]) not in (float, int)
                or not math.isfinite(t["warm_seconds"]["p50"])
                or t["warm_seconds"]["p50"] <= 0
                for t in timings
            ):
                raise ValueError(
                    "Comparison requires finite positive inference timings"
                )
        ot = statistics.fmean(t["warm_seconds"]["p50"] for t in ours["timing"])
        bt = statistics.fmean(t["warm_seconds"]["p50"] for t in reference["timing"])
        result.update(
            speedup=bt / ot,
            ours_p50_mean_ms=ot * 1000,
            reference_p50_mean_ms=bt * 1000,
            timing_aggregation="mean of eight matched window/device P50 values; SP1",
        )
    return result


def validate_cell_rows(rows, identity, *, timing_only=False):
    """Bind reused/published workers to their requested scientific cell."""
    expected = {
        "model": identity["model"],
        "views": identity["case"]["views"],
        "content_hw": identity["case"]["content_hw"],
    }
    if timing_only:
        if identity["model"] != "ours_sp8":
            raise ValueError("Timing-only cell must use the SP8 model")
        views = identity["case"]["views"]
        expected.update(
            model_identity=CHECKPOINT_SHA,
            scene_parallel_size=8,
            window_sha256=input_spec(views)["files"][
                f"manifests/scannetpp_eval_{views}v.json"
            ],
        )
    for row in rows:
        # A killed worker may only have a failure receipt. Any identity it did
        # record must still agree; successful workers must have every field.
        for key, value in expected.items():
            if (row["status"] == "complete" or key in row) and row.get(key) != value:
                raise ValueError(f"Worker output differs from requested cell: {key}")


def summarize(
    rows, replicas=8, expected_samples=48, timing_only=False, quality_only=False
):
    if timing_only and quality_only:
        raise ValueError("Timing-only and quality-only are mutually exclusive")
    if len(rows) != replicas or sorted(r.get("replica") for r in rows) != list(
        range(replicas)
    ):
        raise ValueError("Missing or duplicated replica reports")
    statuses = [r["status"] for r in rows]
    if any(s not in ("complete", "failed", "capacity_limit") for s in statuses):
        raise ValueError("Unknown replica status")
    status = (
        "failed"
        if "failed" in statuses
        else "capacity_limit"
        if "capacity_limit" in statuses
        else "complete"
    )
    result = {"status": status, "replicas": rows, "quality": None, "timing": None}
    if status != "complete":
        result["errors"] = [
            {"replica": r["replica"], "status": r["status"], "error": r.get("error")}
            for r in rows
            if r["status"] != "complete"
        ]
        return result
    validate_finite(rows)
    if timing_only:
        for r in rows:
            if [t.get("sample_index") for t in r["timing"]] != list(range(8)):
                raise ValueError(
                    "SP8 requires all eight common timing windows on every rank"
                )
        result["timing"] = rows[0]["timing"]
        return result
    identities = [
        (
            r["model"],
            r["model_identity"],
            r["views"],
            r["content_hw"],
            r["window_sha256"],
        )
        for r in rows
    ]
    if any(i != identities[0] for i in identities[1:]):
        raise ValueError("Replica model/protocol identity mismatch")
    if quality_only:
        if any(r["timing"] for r in rows):
            raise ValueError("Quality-only results cannot contain timing claims")
    elif any(
        len(r["timing"]) != 1 or r["timing"][0]["sample_index"] != r["replica"]
        for r in rows
    ):
        raise ValueError("Each independent replica must time its first fixed window")
    samples = [s for r in rows for s in r["rows"]]
    if any(
        [s["sample_index"] for s in r["rows"]]
        != list(range(r["replica"], expected_samples, replicas))
        for r in rows
    ):
        raise ValueError("Replica sample ownership differs from the fixed partition")
    if sorted(s["sample_index"] for s in samples) != list(range(expected_samples)):
        raise ValueError("Evaluation must cover all 48 windows exactly once")
    # Metric values have explicit keys; identity integers (sample IDs/counts) are
    # not averaged. Nested metrics retain their original per-window evidence.
    excluded = {"sample_index", "scene_id", "frame_ids", "prediction_to_metric_scale"}
    if any(set(s) != set(samples[0]) for s in samples):
        raise ValueError("Per-window metric fields differ")
    keys = set(samples[0]) - excluded
    quality = {}
    supports = {}
    for key in sorted(keys):
        values = [s[key] for s in samples]
        if all(v is None or type(v) in (int, float) for v in values):
            available = [v for v in values if v is not None]
            supports[key] = len(available)
            quality[key] = statistics.fmean(available) if available else None
    result.update(
        quality=quality,
        metric_window_counts=supports,
        sample_count=len(samples),
        scene_count=len({s["scene_id"] for s in samples}),
        aggregation="unweighted per-window mean; original nested rows retained",
        timing=[
            dict(replica=r["replica"], environment=r["environment"], **t)
            for r in rows
            for t in r["timing"]
        ],
    )
    return result


def publish_cell(directory, roots, identity, replicas=8, timing_only=False):
    directory = Path(directory)
    rows = [
        json.loads((directory / f"replica{r}/result.json").read_text())
        for r in range(replicas)
    ]
    validate_cell_rows(rows, identity, timing_only=timing_only)
    summary = summarize(rows, replicas, timing_only=timing_only)
    atomic_json(directory / "cell.json", dict(identity=identity, **summary))
    pub = Publisher(directory, roots)
    pub.close(timeout_seconds=300)
    return summary
