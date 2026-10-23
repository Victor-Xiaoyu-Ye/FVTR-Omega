"""Compare compatible reconstruction measurement artifacts offline."""

import argparse
import html
import json
import math
import statistics
from pathlib import Path

ENVIRONMENT = (
    "device_name",
    "device_type",
    "torch_version",
    "torch_npu_version",
    "local_world_size",
    "world_size",
    "cpu_threads",
)
CASE = (
    "scene_id",
    "frame_ids",
    "window_sha256",
    "input_shape",
    "precision",
    "input_dtype",
    "model_parameter_dtypes",
    "output_tasks",
    "warmup",
    "iterations",
    "scope",
)
GEOMETRY = (
    "manifest_sha256",
    "window_sha256",
    "resolution",
    "views",
    "min_valid_fraction",
    "metric_protocol",
)
QUALITY = (
    "depth_absrel",
    "depth_delta1",
    "camera_relative_rotation_deg",
    "scene_point_l1",
    "depth_log_gradient_mae",
    "depth_edge_absrel",
    "depth_valid_neighbor_pairs",
    "depth_edge_pixels",
)
TOKENS = (
    "native_encoder_patch_tokens_per_view",
    "patch_tokens_per_view",
    "prefix_tokens_per_view",
    "total_tokens_per_view",
)


def percentile(values, fraction):
    values = sorted(values)
    index = (len(values) - 1) * fraction
    low, high = math.floor(index), math.ceil(index)
    return values[low] + (values[high] - values[low]) * (index - low)


def finite(value, label, positive=False):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"Nonfinite/non-numeric {label}")
    if positive and value <= 0:
        raise ValueError(f"Nonpositive {label}")
    return value


def require_equal(actual, expected, label):
    if actual != expected:
        raise ValueError(f"Incompatible {label}: {actual!r} != {expected!r}")


def index_measurement(document):
    if (
        document.get("status") != "complete"
        or document.get("schema") != "fvtr-reconstruction-measurement-v1"
    ):
        raise ValueError("Expected a complete reconstruction measurement v1")
    world = document["environment"]["world_size"]
    if isinstance(world, bool) or not isinstance(world, int) or world < 1:
        raise ValueError("Invalid measurement world_size")
    rows, environments = {}, {}
    for record in document["all_ranks"]:
        environment = record["environment"]
        rank = environment["rank"]
        if isinstance(rank, bool) or not isinstance(rank, int) or rank in environments:
            raise ValueError("Invalid or duplicate measurement rank")
        require_equal(environment["world_size"], world, "rank world_size")
        environments[rank] = {key: environment[key] for key in ENVIRONMENT}
        for case in record["timing"]:
            if case["protocol"] not in {"1v", "2v", "4v", "8v", "16v"}:
                raise ValueError("Unknown timing protocol")
            key = (rank, case["protocol"], case["sample_index"])
            if type(case["sample_index"]) is not int or case["sample_index"] < 0:
                raise ValueError("Invalid timing sample index")
            if key in rows:
                raise ValueError("Duplicate timing case")
            require_equal(
                case["schema"], "fvtr-inference-benchmark-v1", "timing schema"
            )
            require_equal(
                case["output_tasks"], document["output_tasks"], "output tasks"
            )
            shape = case["input_shape"]
            if (
                len(shape) != 5
                or any(type(n) is not int or n < 1 for n in shape)
                or shape[2] != 3
            ):
                raise ValueError("Invalid timing input shape")
            require_equal(shape[1], int(case["protocol"][:-1]), "protocol views")
            if len(case["frame_ids"]) != shape[1]:
                raise ValueError("Timing frame identity count differs from views")
            for name in ("warmup", "iterations"):
                if type(case[name]) is not int or case[name] < 1:
                    raise ValueError(f"Invalid timing {name}")
            samples = case["warm_seconds"]["samples"]
            if len(samples) != case["iterations"] or not samples:
                raise ValueError("Warm samples differ from iteration count")
            for value in samples:
                finite(value, "warm latency", positive=True)
            for name, expected in (
                ("mean", statistics.fmean(samples)),
                ("p50", percentile(samples, 0.5)),
                ("p90", percentile(samples, 0.9)),
            ):
                value = finite(case["warm_seconds"][name], name, positive=True)
                if not math.isclose(value, expected, rel_tol=1e-7, abs_tol=1e-12):
                    raise ValueError(f"Stored {name} differs from raw timing samples")
            rows[key] = case
    require_equal(set(environments), set(range(world)), "complete rank set")
    require_equal(
        {key: document["environment"][key] for key in ENVIRONMENT},
        environments[document["environment"]["rank"]],
        "top-level environment",
    )
    keys = {(p, i) for rank, p, i in rows if rank == 0}
    if not keys:
        raise ValueError("No timing cases")
    for rank in environments:
        require_equal(
            {(p, i) for r, p, i in rows if r == rank}, keys, "rank case coverage"
        )
        for protocol, index in keys:
            for field in CASE:
                require_equal(
                    rows[(rank, protocol, index)][field],
                    rows[(0, protocol, index)][field],
                    f"rank {rank} {field}",
                )
    if not document["quality_enabled"] and document["quality"]:
        raise ValueError("Timing-only measurement unexpectedly contains quality")
    for protocol in {key[1] for key in rows}:
        quality = document["quality"].get(protocol)
        if document["quality_enabled"] and quality is None:
            raise ValueError("Complete quality measurement is missing a protocol")
        if quality:
            actual = quality["protocol"]
            for (_, name, _), row in rows.items():
                if name == protocol:
                    require_equal(
                        actual["window_sha256"],
                        row["window_sha256"],
                        "quality/timing windows",
                    )
                    require_equal(
                        actual["resolution"],
                        row["input_shape"][-2:],
                        "quality/timing resolution",
                    )
                    require_equal(
                        actual["views"], row["input_shape"][1], "quality/timing views"
                    )
            for key in QUALITY:
                if quality["metrics"].get(key) is not None:
                    finite(quality["metrics"][key], key)
    return rows, environments


def quality_contract(quality):
    protocol = quality["protocol"]
    train = protocol["train"]
    return {
        **{key: protocol[key] for key in GEOMETRY},
        "train": {
            "bf16": train["bf16"],
            "loss_weights": train["loss_weights"],
            "pose_metrics": train.get("pose_metrics", False),
        },
        "detail_metrics": protocol.get("detail_metrics"),
        "scene_frame_ids_sha256": protocol.get("scene_frame_ids_sha256"),
        "spatial_protocol": protocol.get("spatial_protocol"),
    }


def summarize(cases):
    samples = [sample for case in cases for sample in case["warm_seconds"]["samples"]]
    shapes = {tuple(case["input_shape"]) for case in cases}
    if len(shapes) != 1:
        raise ValueError("Cannot pool different shapes within one protocol")
    b, v, *_ = next(iter(shapes))
    result = {
        "cases": len(cases),
        "samples": len(samples),
        "p50_ms": 1000 * percentile(samples, 0.5),
        "p90_ms": 1000 * percentile(samples, 0.9),
        "mean_ms": 1000 * statistics.fmean(samples),
        "images_per_second_per_device": b * v / statistics.fmean(samples),
    }
    for name in ("allocated", "reserved"):
        values = [case["memory"][f"peak_{name}_bytes"] for case in cases]
        if any(value is None for value in values) and any(
            value is not None for value in values
        ):
            raise ValueError("Inconsistent device memory availability")
        result[f"peak_{name}_bytes"] = (
            None
            if values[0] is None
            else max(finite(value, "peak memory", positive=True) for value in values)
        )
    for key in TOKENS:
        values = {case.get(key) for case in cases}
        if len(values) != 1:
            raise ValueError(f"Inconsistent {key} within one protocol")
        result[key] = values.pop()
        if result[key] is not None and (
            type(result[key]) is not int
            or result[key] < (0 if key == "prefix_tokens_per_view" else 1)
        ):
            raise ValueError(f"Invalid token count {key}")
    if (
        result["patch_tokens_per_view"] is not None
        and result["prefix_tokens_per_view"] is not None
    ):
        require_equal(
            result["total_tokens_per_view"],
            result["patch_tokens_per_view"] + result["prefix_tokens_per_view"],
            "total token count",
        )
    return result


def compare(documents, baseline):
    if baseline not in documents or len(documents) < 2:
        raise ValueError("Select an existing baseline and at least two models")
    indexed = {label: index_measurement(doc) for label, doc in documents.items()}
    base_rows, base_env = indexed[baseline]
    contracts = {}
    for label, (rows, environment) in indexed.items():
        require_equal(
            environment, base_env, f"hardware/software/concurrency for {label}"
        )
        require_equal(set(rows), set(base_rows), f"timing cases for {label}")
        for key, row in rows.items():
            for field in CASE:
                require_equal(
                    row[field], base_rows[key][field], f"{label} {key} {field}"
                )
        for name, quality in documents[label]["quality"].items():
            contract = quality_contract(quality)
            if name in contracts:
                require_equal(
                    contract, contracts[name], f"{label} quality protocol {name}"
                )
            contracts[name] = contract
    summaries, cases = {}, []
    for label, (rows, _) in indexed.items():
        summaries[label] = {}
        for protocol in sorted({key[1] for key in rows}):
            selected = [row for key, row in rows.items() if key[1] == protocol]
            summary = summarize(selected)
            base = summarize(
                [row for key, row in base_rows.items() if key[1] == protocol]
            )
            summary["speedup_vs_baseline_p50"] = base["p50_ms"] / summary["p50_ms"]
            quality = documents[label]["quality"].get(protocol)
            summary["quality"] = {
                key: quality["metrics"].get(key) if quality else None for key in QUALITY
            }
            summaries[label][protocol] = summary
        for (rank, protocol, index), row in sorted(rows.items()):
            base = base_rows[(rank, protocol, index)]
            cases.append(
                {
                    "model": label,
                    "rank": rank,
                    "protocol": protocol,
                    "sample_index": index,
                    "scene_id": row["scene_id"],
                    "frame_ids": row["frame_ids"],
                    "p50_ms": row["warm_seconds"]["p50"] * 1000,
                    "p90_ms": row["warm_seconds"]["p90"] * 1000,
                    "speedup_vs_baseline_p50": base["warm_seconds"]["p50"]
                    / row["warm_seconds"]["p50"],
                }
            )
    return {
        "schema": "fvtr-reconstruction-comparison-v1",
        "baseline": baseline,
        "aggregation": "pooled warm samples across all matched ranks and windows; throughput remains per device",
        "latency_scope": "resident RGB through requested geometry outputs; excludes I/O and quality evaluation",
        "quality_contracts": contracts,
        "environments": base_env,
        "model_identities": {
            label: doc["model_identity"] for label, doc in documents.items()
        },
        "summaries": summaries,
        "cases": cases,
    }


def render_html(comparison):
    def cell(value):
        return (
            "—"
            if value is None
            else html.escape(f"{value:.4g}" if isinstance(value, float) else str(value))
        )

    headers = [
        "Model",
        "Protocol",
        "AbsRel↓",
        "δ1↑",
        "Relative rotation °↓",
        "Point L1↓",
        "Log-depth gradient MAE↓",
        "Depth-edge AbsRel↓",
        "Valid neighboring pairs",
        "Depth-edge pixels",
        "P50 ms",
        "P90 ms",
        "Speedup P50",
        "Images/s/device",
        "Peak allocated bytes",
        "Peak reserved bytes",
        "Native patches",
        "Backend patches",
        "Prefix",
        "Total tokens",
    ]
    rows = []
    for label, protocols in comparison["summaries"].items():
        for name, item in protocols.items():
            values = [
                label,
                name,
                *(item["quality"][key] for key in QUALITY),
                item["p50_ms"],
                item["p90_ms"],
                item["speedup_vs_baseline_p50"],
                item["images_per_second_per_device"],
                item["peak_allocated_bytes"],
                item["peak_reserved_bytes"],
                *(item[key] for key in TOKENS),
            ]
            rows.append(
                "<tr>"
                + "".join("<td>" + cell(value) + "</td>" for value in values)
                + "</tr>"
            )
    return (
        "<!doctype html><html lang='en'><meta charset='utf-8'><title>Reconstruction comparison</title>"
        "<style>body{font:15px system-ui;margin:24px}table{border-collapse:collapse}"
        "th,td{border:1px solid #ccc;padding:8px;text-align:right}th{background:#eee}</style>"
        "<h1>Reconstruction accuracy and inference</h1><p>Baseline: "
        + html.escape(comparison["baseline"])
        + "</p><p>"
        + html.escape(comparison["aggregation"])
        + "</p><p>"
        + html.escape(comparison["latency_scope"])
        + "</p><p>Missing quality/memory values are unavailable, not zero. "
        "Patch compression is not the same as total-token compression or measured speedup.</p><table><thead><tr>"
        + "".join("<th>" + html.escape(value) + "</th>" for value in headers)
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></html>"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", action="append", required=True, help="LABEL=measurement.json"
    )
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    documents, sources = {}, {}
    for item in args.input:
        label, separator, path = item.partition("=")
        if not separator or not label or not path or label in documents:
            raise ValueError("Each --input requires a unique nonempty LABEL=path")
        documents[label] = json.loads(Path(path).read_text(encoding="utf-8"))
        sources[label] = str(Path(path).resolve())
    result = compare(documents, args.baseline)
    result["sources"] = sources
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    (output / "report.html").write_text(render_html(result), encoding="utf-8")
    print(
        json.dumps(
            {
                "comparison": str(output / "comparison.json"),
                "report": str(output / "report.html"),
            }
        )
    )


if __name__ == "__main__":
    main()
