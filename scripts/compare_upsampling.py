"""Summarize paired LR/HR feature-upsampling experiments without cross-resolution speedups."""

import argparse
import html
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_reconstruction import (
    CASE,
    QUALITY,
    TOKENS,
    compare,
    index_measurement,
    quality_contract,
    require_equal,
    summarize,
)


ARMS = ("lr2", "lr_multi", "hr1", "hr2")
RESOLUTIONS = {"lr": [256, 448], "hr": [512, 896]}
PROTOCOLS = {"lr": {"1v", "2v", "4v", "8v", "16v"}, "hr": {"1v", "2v"}}
TRAIN_VIEWS = {"lr2": [2], "lr_multi": [2, 4, 8, 16], "hr1": [1], "hr2": [2]}


def model_contract(document):
    return {
        key: value
        for key, value in document["config"]["model"].items()
        if not key.endswith("_checkpoint")
    }


def compare_upsampling(documents):
    if not documents or set(documents) - set(ARMS):
        raise ValueError("Use one or more of lr2, lr_multi, hr1, hr2")
    indexed = {arm: index_measurement(document) for arm, document in documents.items()}
    first = next(iter(documents))
    reference = documents[first]
    if not isinstance(reference.get("source_tree"), dict) or not reference[
        "source_tree"
    ].get("sha256"):
        raise ValueError("Measurement source fingerprint is required")
    architecture = model_contract(reference)
    require_equal(architecture.get("name"), "fastvithd_omega", "model family")
    require_equal(
        architecture.get("depth_upsampler"),
        {"type": "pixelshuffle", "scale": 4},
        "learned decoder",
    )
    manifests, identities, summaries, datasets = set(), {}, {}, {}
    spatial_protocol = None
    for arm, document in documents.items():
        rows, environment = indexed[arm]
        config, identity = document["config"], document["model_identity"]
        family = arm[:2]
        require_equal(model_contract(document), architecture, f"{arm} architecture")
        require_equal(
            document["base_hashes"], reference["base_hashes"], f"{arm} base weights"
        )
        require_equal(
            document.get("source_tree"),
            reference["source_tree"],
            f"{arm} measurement source fingerprint",
        )
        require_equal(
            environment, indexed[first][1], f"{arm} hardware/software/concurrency"
        )
        require_equal(
            document["output_tasks"], reference["output_tasks"], f"{arm} output tasks"
        )
        require_equal(
            config["data"]["resolution"], RESOLUTIONS[family], f"{arm} resolution"
        )
        require_equal(
            config["data"].get("view_counts", [config["data"]["views"]]),
            TRAIN_VIEWS[arm],
            f"{arm} configured train views",
        )
        if not document["quality_enabled"]:
            raise ValueError(
                "Upsampling comparison requires complete quality and timing"
            )
        require_equal(
            {key[1] for key in rows}, PROTOCOLS[family], f"{arm} measured protocols"
        )
        require_equal(
            set(document["quality"]), PROTOCOLS[family], f"{arm} quality protocols"
        )
        if identity.get("kind") != "trained_checkpoint" or not identity.get(
            "training_config"
        ):
            raise ValueError(
                "Each arm requires a verified trained checkpoint identity/config"
            )
        if type(identity.get("step")) is not int or identity["step"] < 1:
            raise ValueError("Invalid trained checkpoint step")
        for key in ("sha256", "contract_sha256"):
            value = identity.get(key)
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(c not in "0123456789abcdef" for c in value)
            ):
                raise ValueError(f"Invalid checkpoint {key}")
        source_data = identity.get("training_data")
        if not isinstance(source_data, dict):
            raise ValueError("Verified checkpoint training_data is required for v10")
        require_equal(
            source_data["resolution"],
            RESOLUTIONS[family],
            f"{arm} checkpoint training resolution",
        )
        require_equal(
            source_data.get("view_counts") or [source_data["views"]],
            TRAIN_VIEWS[arm],
            f"{arm} checkpoint training views",
        )
        identities[arm] = dict(
            checkpoint=identity,
            training_views=TRAIN_VIEWS[arm],
            training_views_source="checkpoint_contract",
            resolution=RESOLUTIONS[family],
            completed_steps=identity["step"],
            planned_steps=identity["training_config"].get("steps"),
        )
        summaries[arm], datasets[arm] = {}, {}
        for protocol in sorted(PROTOCOLS[family], key=lambda name: int(name[:-1])):
            quality = document["quality"][protocol]
            specification = quality["protocol"]
            digest = specification.get("scene_frame_ids_sha256")
            if (
                specification.get("protocol_version") != 2
                or not isinstance(digest, str)
                or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
            ):
                raise ValueError("v2 full ordered scene/frame identity is required")
            if (
                type(specification.get("eval_samples")) is not int
                or specification["eval_samples"] < 1
            ):
                raise ValueError("Full quality evaluation sample count is required")
            spatial = specification.get("spatial_protocol")
            if not isinstance(spatial, dict) or not spatial.get("paired_anchor_sha256"):
                raise ValueError("Paired spatial protocol is required")
            require_equal(
                spatial.get("crop_policy"),
                "calibrated_principal_point_center_crop_no_source_upsampling_v1",
                "native source crop policy",
            )
            require_equal(
                spatial.get("crop_aspect_ratio_hw"),
                RESOLUTIONS["lr"],
                "common crop aspect ratio",
            )
            if spatial_protocol is None:
                spatial_protocol = spatial
            require_equal(spatial, spatial_protocol, "paired anchor and crop protocol")
            if (
                specification["views"] == 1
                and quality["metrics"].get("camera_relative_rotation_deg") is not None
            ):
                raise ValueError("Single-frame relative pose must be unavailable")
            for key in ("depth_absrel", "depth_delta1", "scene_point_l1"):
                if quality["metrics"].get(key) is None:
                    raise ValueError(f"Required quality metric is unavailable: {key}")
            manifests.add(specification["manifest_sha256"])
            require_equal(
                identity["training_manifest_sha256"],
                specification["manifest_sha256"],
                f"{arm} train/eval catalog",
            )
            datasets[arm][protocol] = specification
            summary = summarize(
                [row for key, row in rows.items() if key[1] == protocol]
            )
            summary["resolution"] = specification["resolution"]
            summary["evaluation_views"] = specification["views"]
            summary["quality"] = {key: quality["metrics"].get(key) for key in QUALITY}
            summaries[arm][protocol] = summary
    if len(manifests) != 1:
        raise ValueError("All experiments must share one dataset catalog")

    matched = {}
    for left, right in (("lr2", "lr_multi"), ("hr1", "hr2")):
        if left in documents and right in documents:
            # Includes exact windows, shapes, output tasks, all ranks and quality contracts.
            matched[f"{left}_vs_{right}"] = compare(
                {left: documents[left], right: documents[right]}, baseline=left
            )

    cross_resolution = []
    for left in ("lr2", "lr_multi"):
        for right in ("hr1", "hr2"):
            if left not in documents or right not in documents:
                continue
            left_rows, right_rows = indexed[left][0], indexed[right][0]
            for protocol in ("1v", "2v"):
                a, b = datasets[left][protocol], datasets[right][protocol]
                for key in (
                    "manifest_sha256",
                    "scene_frame_ids_sha256",
                    "views",
                    "eval_samples",
                    "min_valid_fraction",
                    "metric_protocol",
                    "detail_metrics",
                ):
                    require_equal(
                        a.get(key), b.get(key), f"cross-resolution {protocol} {key}"
                    )
                require_equal(
                    quality_contract(documents[left]["quality"][protocol])["train"],
                    quality_contract(documents[right]["quality"][protocol])["train"],
                    "cross-resolution quality metric settings",
                )
                require_equal(
                    [2 * n for n in a["resolution"]],
                    b["resolution"],
                    "same-aspect doubled resolution",
                )
                keys = {key for key in left_rows if key[1] == protocol}
                require_equal(
                    keys,
                    {key for key in right_rows if key[1] == protocol},
                    "paired cross-resolution timing coverage",
                )
                for key in keys:
                    for field in CASE:
                        if field not in ("window_sha256", "input_shape"):
                            require_equal(
                                left_rows[key][field],
                                right_rows[key][field],
                                f"paired cross-resolution {key} {field}",
                            )
                cross_resolution.append(
                    dict(
                        arms=[left, right],
                        protocol=protocol,
                        scene_frame_ids_sha256=a["scene_frame_ids_sha256"],
                        interpretation="paired scene/frame identities at different pixel counts; quality-latency overview, no same-input speedup",
                    )
                )
    return dict(
        schema="fvtr-upsampling-comparison-v1",
        status="complete" if set(documents) == set(ARMS) else "partial",
        missing_arms=[arm for arm in ARMS if arm not in documents],
        architecture=architecture,
        manifest_sha256=next(iter(manifests)),
        spatial_protocol=spatial_protocol,
        model_identities=identities,
        summaries=summaries,
        matched_same_resolution=matched,
        cross_resolution_pairing=cross_resolution,
        comparison_scope="Identical learned feature-upsampling architecture; LR 256x448 at 1/2/4/8/16 evaluation frames, HR 512x896 at 1/2. Max 16 frames. Different resolutions are not same-input speedups.",
        caveats=[
            "Depth targets are DL3DV pseudo geometry; lower scalar errors do not guarantee fine structures.",
            "The HR1 run does not train cross-frame geometry; its 2-frame result tests transfer only.",
            "Single-view relative pose is unavailable, not zero; depth-edge metrics can be unavailable when there are no valid edges.",
            "More frames or pixels increase data/compute per optimizer update. Same update count is not equal image or pixel budget.",
            "Gradient and edge diagnostics use native pixel spacing and masks. Cross-resolution values are descriptive; matched-resolution comparisons establish detail improvements.",
            "Latency pools synchronized warm per-device samples; training DI_throughput is excluded.",
        ],
    )


def render_html(result):
    def cell(value):
        return (
            "—"
            if value is None
            else html.escape(f"{value:.4g}" if isinstance(value, float) else str(value))
        )

    columns = [
        "训练组",
        "训练帧数",
        "Checkpoint step",
        "输入分辨率",
        "评估帧数",
        "AbsRel ↓",
        "δ1 ↑",
        "相对旋转 ° ↓",
        "点 L1 ↓",
        "Log-depth 梯度 MAE ↓",
        "边缘 AbsRel ↓",
        "P50 ms",
        "P90 ms",
        "峰值 allocated GiB",
        "Encoder patches",
        "Backend patches",
        "Prefix",
    ]
    rows = []
    for arm in ARMS:
        for protocol, value in result["summaries"].get(arm, {}).items():
            identity = result["model_identities"][arm]
            quality = value["quality"]
            memory = value["peak_allocated_bytes"]
            values = [
                arm,
                "/".join(map(str, identity["training_views"])),
                identity["completed_steps"],
                "×".join(map(str, value["resolution"])),
                protocol[:-1],
                *(quality.get(key) for key in QUALITY[:6]),
                value["p50_ms"],
                value["p90_ms"],
                None if memory is None else memory / 1024**3,
                *(value.get(key) for key in TOKENS[:3]),
            ]
            rows.append(
                "<tr>"
                + "".join("<td>" + cell(item) + "</td>" for item in values)
                + "</tr>"
            )
    identities = "".join(
        "<li>"
        + html.escape(
            arm
            + ": step "
            + str(value["completed_steps"])
            + ", SHA256 "
            + value["checkpoint"]["sha256"]
        )
        + "</li>"
        for arm, value in result["model_identities"].items()
    )
    notes = "".join("<li>" + html.escape(note) + "</li>" for note in result["caveats"])
    return (
        "<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>FVTR-Ω 可学习深度恢复实验</title>"
        "<style>body{font:15px system-ui;margin:28px;color:#183042}h1{font-size:28px}table{border-collapse:collapse;white-space:nowrap}th,td{padding:9px;border:1px solid #ccd5de;text-align:right}th{background:#eaf1f5}li{margin:7px 0}.scroll{overflow:auto}.note{background:#eff6fa;padding:14px}</style>"
        "<h1>FVTR-Ω 可学习深度恢复实验</h1><p class='note'>低分辨率和高分辨率使用同一可学习结构；LR 评估 1/2/4/8/16 帧，HR 评估 1/2 帧。跨分辨率仅展示精度、时延和显存，不计算同输入加速比。缺项显示 —，不填零。</p>"
        "<p>报告状态："
        + html.escape(result["status"])
        + "；待补实验："
        + html.escape(", ".join(result["missing_arms"]) or "无")
        + "</p><div class='scroll'><table><thead><tr>"
        + "".join("<th>" + html.escape(name) + "</th>" for name in columns)
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div><h2>比较边界</h2><ul>"
        + notes
        + "</ul><h2>权重身份</h2><ul>"
        + identities
        + "</ul></html>"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        help="lr2|lr_multi|hr1|hr2=measurement.json",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    documents, sources = {}, {}
    for argument in args.input:
        label, separator, path = argument.partition("=")
        if not separator or label in documents or label not in ARMS or not path:
            raise ValueError("Each --input requires a unique supported ARM=path")
        documents[label] = json.loads(Path(path).read_text(encoding="utf-8"))
        sources[label] = str(Path(path).resolve())
    result = compare_upsampling(documents)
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
            dict(
                status=result["status"],
                comparison=str(output / "comparison.json"),
                report=str(output / "report.html"),
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
