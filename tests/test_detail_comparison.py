import importlib.util
import hashlib
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "detail_compare", ROOT / "scripts/compare_detail_v12.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def documents():
    result = {}
    for arm in module.ARMS:
        cfg = yaml.safe_load(
            (ROOT / f"configs/scannetpp_detail_v12_{arm}.yaml").read_text()
        )
        contract = dict(
            schema="fvtr-training-v10",
            model=cfg["model"],
            train=cfg["train"],
            initialization={
                "source_pointer": {
                    "sha256": cfg["initialization"]["expected_source_sha256"]
                }
            },
            manifest_sha256="fixed",
            evaluation=cfg["evaluation"],
        )
        metrics = {k: 0.2 for k in module.METRICS}
        rows = [dict(phase="val", step=0, **metrics)]
        final = dict(metrics)
        if arm == "combined":
            final["depth_edge_absrel"] = 0.15
        rows.extend(dict(phase=p, step=1000, **final) for p in ["val", "val_1v"])
        rows.extend(
            dict(
                phase="train",
                step=i,
                seconds=1.0,
                DI_throughput=10.0,
                peak_memory_bytes=1024,
            )
            for i in range(1, 1001)
        )
        result[arm] = {"run": {"contract": contract}, "metrics": rows}
    return result


def test_comparison_uses_control_and_does_not_claim_inference_speed():
    result = module.compare(documents())
    assert result["arms"]["combined"]["detail_candidate"]
    assert result["arms"]["combined"]["error_reduction_percent_vs_control"][
        "depth_edge_absrel"
    ] == pytest.approx(25)
    assert not result["arms"]["control"]["detail_candidate"]
    assert not result["followup"]["automatic"]


@pytest.mark.parametrize("kind", ["data", "budget", "initial", "history", "nonfinite"])
def test_mismatches_fail(kind):
    docs = documents()
    d = docs["skip"]
    if kind == "data":
        d["run"]["contract"]["manifest_sha256"] = "different"
    if kind == "budget":
        d["run"]["contract"]["train"]["steps"] = 2000
    if kind == "initial":
        d["metrics"][0]["depth_absrel"] = 0.3
    if kind == "history":
        d["metrics"].pop()
    if kind == "nonfinite":
        d["metrics"][1]["depth_edge_absrel"] = float("nan")
    with pytest.raises(ValueError):
        module.compare(docs)


def test_cli_creates_portable_reports_and_dual_publishes(tmp_path, monkeypatch):
    docs = documents()
    args = [
        "compare_detail_v12",
        "--output",
        str(tmp_path / "output"),
        "--backend",
        "local",
    ]
    for arm, document in docs.items():
        root = tmp_path / arm
        (root / "review").mkdir(parents=True)
        contract = document["run"]["contract"]
        digest = hashlib.sha256(
            json.dumps(contract, sort_keys=True).encode()
        ).hexdigest()
        (root / "run.json").write_text(
            json.dumps(dict(contract=contract, contract_sha256=digest))
        )
        (root / "final.json").write_text(
            json.dumps(dict(step=1000, contract_sha256=digest))
        )
        (root / "metrics.jsonl").write_text(
            "\n".join(json.dumps(x) for x in document["metrics"])
        )
        (root / "review/report.html").write_text("<html>test-only cloud report</html>")
        args += ["--arm", f"{arm}={root}"]
    for destination in ["mirror_a", "mirror_b"]:
        args += ["--publish-root", str(tmp_path / destination)]
    monkeypatch.setattr(sys, "argv", args)
    module.main()
    for name in ["comparison.json", "report.html", "combined.html"]:
        assert (tmp_path / "output" / name).read_bytes() == (
            tmp_path / "mirror_a" / name
        ).read_bytes()
        assert (tmp_path / "mirror_a" / name).read_bytes() == (
            tmp_path / "mirror_b" / name
        ).read_bytes()
