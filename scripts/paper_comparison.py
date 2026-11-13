"""Keep verified quality when device models differ, without inventing speedups."""

import html
import json
from collections import Counter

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
from compare_reconstruction import (
    render_html as render_strict_html,
)


def _validate_contracts(documents, indexed, baseline):
    base_rows, base_environment = indexed[baseline]
    contracts, differences = {}, []
    for label, (rows, environment) in indexed.items():
        require_equal(set(environment), set(base_environment), f"{label} rank set")
        for rank, values in environment.items():
            name = values["device_name"]
            if (
                not isinstance(name, str)
                or not name.strip()
                or name.lower()
                in {
                    "unknown",
                    "unavailable",
                    "none",
                    "n/a",
                }
            ):
                raise ValueError(f"Unknown device model for {label} rank {rank}")
            expected = base_environment[rank]
            require_equal(
                {key: value for key, value in values.items() if key != "device_name"},
                {key: value for key, value in expected.items() if key != "device_name"},
                f"hardware/software/concurrency except device_name for {label} rank {rank}",
            )
            if name != expected["device_name"]:
                differences.append(
                    {
                        "model": label,
                        "rank": rank,
                        "field": "device_name",
                        "actual": name,
                        "baseline": expected["device_name"],
                    }
                )
        require_equal(set(rows), set(base_rows), f"timing cases for {label}")
        for key, row in rows.items():
            for field in CASE:
                require_equal(
                    row[field], base_rows[key][field], f"{label} {key} {field}"
                )
        if not documents[label]["quality_enabled"]:
            raise ValueError(
                f"Hardware differs but quality evidence is unavailable: {label}"
            )
        require_equal(
            set(documents[label]["quality"]),
            set(documents[baseline]["quality"]),
            f"{label} quality protocol coverage",
        )
        for name, quality in documents[label]["quality"].items():
            contract = quality_contract(quality)
            if name in contracts:
                require_equal(
                    contract, contracts[name], f"{label} quality protocol {name}"
                )
            contracts[name] = contract
    return contracts, differences


def _timing_groups(documents, indexed, baseline):
    groups = {}
    for label, (_, environment) in indexed.items():
        key = json.dumps(environment, sort_keys=True)
        groups.setdefault(key, []).append(label)
    results = {}
    for labels in groups.values():
        if len(labels) < 2:
            continue
        group_baseline = baseline if baseline in labels else labels[0]
        results[f"group_{len(results) + 1}"] = compare(
            {label: documents[label] for label in labels}, group_baseline
        )
    return results


def compare_for_suite(documents, baseline):
    """Allow only device_name differences to defer timing, never protocol errors.

    Fully matched groups retain the strict comparator and every original rank.
    There is no automatic rank selection, device renaming or broad exception fallback.
    """
    if baseline not in documents or len(documents) < 2:
        raise ValueError("Select an existing baseline and at least two models")
    indexed = {label: index_measurement(doc) for label, doc in documents.items()}
    base_environment = indexed[baseline][1]
    if all(environment == base_environment for _, environment in indexed.values()):
        result = compare(documents, baseline)
        result.update(timing_status="compatible", timing_pending=[], timing_groups={})
        return result
    contracts, differences = _validate_contracts(documents, indexed, baseline)
    summaries = {}
    for label, (rows, _) in indexed.items():
        summaries[label] = {}
        for protocol in sorted(documents[label]["quality"]):
            # Still validate all samples, token counts and memory availability.
            checked = summarize(
                [row for key, row in rows.items() if key[1] == protocol]
            )
            summaries[label][protocol] = {
                **{key: checked[key] for key in ("cases", "samples", *TOKENS)},
                **{
                    key: None
                    for key in (
                        "p50_ms",
                        "p90_ms",
                        "mean_ms",
                        "images_per_second_per_device",
                        "peak_allocated_bytes",
                        "peak_reserved_bytes",
                        "speedup_vs_baseline_p50",
                    )
                },
                "quality": {
                    key: documents[label]["quality"][protocol]["metrics"].get(key)
                    for key in QUALITY
                },
            }
    return {
        "schema": "fvtr-paper-quality-comparison-v1",
        "baseline": baseline,
        "timing_status": "incompatible_hardware",
        "timing_pending": [
            {
                "reason": "device_name differs across measurements; no pooled cross-hardware timing or speedup",
                "differences": differences,
            }
        ],
        "aggregation": "Quality uses identical geometry/metric/precision protocols; hardware is disclosed per model.",
        "latency_scope": "N/A across hardware groups; original measurements remain unchanged.",
        "quality_contracts": contracts,
        "environments_by_model": {
            label: environment for label, (_, environment) in indexed.items()
        },
        "model_identities": {
            label: doc["model_identity"] for label, doc in documents.items()
        },
        "summaries": summaries,
        "cases": [],
        "timing_groups": _timing_groups(documents, indexed, baseline),
    }


def render_html(comparison):
    if comparison.get("timing_status") != "incompatible_hardware":
        return render_strict_html(comparison)

    def cell(value):
        return (
            "N/A"
            if value is None
            else html.escape(f"{value:.4g}" if isinstance(value, float) else str(value))
        )

    def table(headers, rows):
        return (
            "<table><thead><tr>"
            + "".join(f"<th>{cell(h)}</th>" for h in headers)
            + (
                "</tr></thead><tbody>"
                + "".join(
                    "<tr>"
                    + "".join(f"<td>{cell(value)}</td>" for value in row)
                    + "</tr>"
                    for row in rows
                )
                + "</tbody></table>"
            )
        )

    rows = []
    for label, protocols in comparison["summaries"].items():
        counts = Counter(
            row["device_name"]
            for row in comparison["environments_by_model"][label].values()
        )
        devices = ", ".join(
            f"{name} x {count}" for name, count in sorted(counts.items())
        )
        for protocol, summary in protocols.items():
            rows.append(
                [
                    label,
                    protocol,
                    devices,
                    *(summary["quality"][key] for key in QUALITY),
                    *(summary[key] for key in TOKENS),
                    None,
                ]
            )
    body = table(
        [
            "Model",
            "Protocol",
            "Recorded devices",
            *QUALITY,
            *TOKENS,
            "Cross-hardware speedup (N/A)",
        ],
        rows,
    )
    for name, group in comparison["timing_groups"].items():
        body += f"<h2>Independent matched-environment timing: {cell(name)}</h2>"
        body += f"<p>Group baseline: {cell(group['baseline'])}; all original ranks retained. Ratios apply only within this group.</p>"
        group_rows = []
        for label, protocols in group["summaries"].items():
            for protocol, summary in protocols.items():
                group_rows.append(
                    [
                        label,
                        protocol,
                        summary["p50_ms"],
                        summary["p90_ms"],
                        summary["speedup_vs_baseline_p50"],
                    ]
                )
        body += table(
            ["Model", "Protocol", "P50 ms", "P90 ms", "Within-group speedup"],
            group_rows,
        )
    return (
        "<!doctype html><html lang='en'><meta charset='utf-8'><title>Paper quality comparison</title>"
        "<style>body{font:15px system-ui;margin:24px}table{border-collapse:collapse}"
        "th,td{border:1px solid #ccc;padding:8px;text-align:right}th{background:#eee}</style>"
        "<h1>Quality comparison; cross-hardware timing unavailable</h1>"
        "<p>Device models differ. Cross-hardware latency, memory ranking and speedup are N/A, not zero. "
        "Quality/precision/window/software protocols passed. No ranks were selected or renamed. "
        "Original measurement artifacts retain their own timing and hardware evidence.</p>"
        + body
        + "</html>"
    )
