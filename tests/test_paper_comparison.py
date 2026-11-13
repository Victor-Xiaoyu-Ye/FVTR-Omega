"""Hardware changes defer timing without hiding invalid scientific protocols."""

import copy
import json
import sys
from pathlib import Path

import pytest
from test_reconstruction_comparison import measurement

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_reconstruction import compare
from paper_comparison import compare_for_suite, render_html


def devices(names, scale=1.0):
    doc = measurement(scale=scale)
    template = doc["all_ranks"][0]
    doc["all_ranks"] = []
    for rank, name in enumerate(names):
        record = copy.deepcopy(template)
        record["environment"].update(
            rank=rank, world_size=len(names), local_world_size=8, device_name=name
        )
        doc["all_ranks"].append(record)
    doc["environment"] = copy.deepcopy(doc["all_ranks"][0]["environment"])
    return doc


def documents():
    return {
        "native": devices(["Ascend910B1"] * 16 + ["Ascend910B2"] * 8),
        "pool4": devices(["Ascend910B2"] * 24, scale=0.5),
    }


def test_actual_mixed_allocation_keeps_quality_but_no_cross_hardware_numbers():
    docs = documents()
    original = json.dumps(docs, sort_keys=True)
    with pytest.raises(ValueError, match="hardware/software"):
        compare(docs, "native")
    result = compare_for_suite(docs, "native")
    assert result["timing_status"] == "incompatible_hardware"
    assert len(result["timing_pending"][0]["differences"]) == 16
    assert result["timing_groups"] == {}
    assert result["cases"] == []
    for label, protocols in result["summaries"].items():
        for name, summary in protocols.items():
            assert (
                summary["quality"]["depth_absrel"]
                == docs[label]["quality"][name]["metrics"]["depth_absrel"]
            )
            for key in (
                "p50_ms",
                "p90_ms",
                "mean_ms",
                "images_per_second_per_device",
                "speedup_vs_baseline_p50",
                "peak_allocated_bytes",
                "peak_reserved_bytes",
            ):
                assert summary[key] is None
    assert json.dumps(docs, sort_keys=True) == original
    page = render_html(result)
    assert "Cross-hardware speedup (N/A)" in page
    assert "Ascend910B1 x 16, Ascend910B2 x 8" in page
    assert "Ascend910B2 x 24" in page
    assert "N/A, not zero" in page


def test_matched_allocation_keeps_original_strict_timing():
    docs = {
        "native": devices(["Ascend910B2"] * 24),
        "pool4": devices(["Ascend910B2"] * 24, 0.5),
    }
    strict = compare(docs, "native")
    result = compare_for_suite(docs, "native")
    for key, value in strict.items():
        assert result[key] == value
    assert result["timing_status"] == "compatible"
    assert result["summaries"]["pool4"]["2v"]["speedup_vs_baseline_p50"] == 2.0
    assert "Speedup P50" in render_html(result)


def test_three_arms_have_separate_fully_matched_group_without_selecting_ranks():
    docs = documents()
    docs["fastvit"] = devices(["Ascend910B2"] * 24, 0.25)
    result = compare_for_suite(docs, "native")
    group = result["timing_groups"]["group_1"]
    assert group["baseline"] == "pool4"
    assert set(group["summaries"]) == {"pool4", "fastvit"}
    assert set(group["environments"]) == set(range(24))
    assert group["summaries"]["fastvit"]["2v"]["speedup_vs_baseline_p50"] == 2
    assert result["summaries"]["fastvit"]["2v"]["speedup_vs_baseline_p50"] is None
    assert "Group baseline: pool4" in render_html(result)


@pytest.mark.parametrize(
    "field,value",
    [
        ("device_type", "cuda"),
        ("torch_version", "2.8"),
        ("torch_npu_version", "other"),
        ("cpu_threads", 8),
        ("local_world_size", 4),
    ],
)
def test_other_environment_changes_are_not_downgraded(field, value):
    docs = documents()
    docs["pool4"]["environment"][field] = value
    for rank in docs["pool4"]["all_ranks"]:
        rank["environment"][field] = value
    with pytest.raises(ValueError, match="hardware/software/concurrency"):
        compare_for_suite(docs, "native")


@pytest.mark.parametrize(
    "field,value",
    [
        ("precision", "fp32"),
        ("input_dtype", "torch.bfloat16"),
        ("scene_id", "other-scene"),
        ("frame_ids", ["other0", "other1"]),
        ("scope", {"timing": "unsynchronized"}),
    ],
)
def test_case_identity_and_precision_still_rejected(field, value):
    docs = documents()
    for rank in docs["pool4"]["all_ranks"]:
        rank["timing"][0][field] = value
    with pytest.raises(ValueError):
        compare_for_suite(docs, "native")


@pytest.mark.parametrize(
    "field,value",
    [
        ("manifest_sha256", "other"),
        ("min_valid_fraction", 0.25),
        ("metric_protocol", "median_aligned"),
        ("window_sha256", "other-window"),
    ],
)
def test_quality_contract_cannot_be_relaxed_with_hardware(field, value):
    docs = documents()
    docs["pool4"]["quality"]["2v"]["protocol"][field] = value
    with pytest.raises(ValueError):
        compare_for_suite(docs, "native")


def test_unknown_device_and_missing_quality_are_not_success():
    docs = documents()
    docs["pool4"]["all_ranks"][7]["environment"]["device_name"] = "unknown"
    with pytest.raises(ValueError, match="Unknown device"):
        compare_for_suite(docs, "native")
    docs = documents()
    docs["pool4"].update(quality_enabled=False, quality={})
    with pytest.raises(ValueError, match="quality evidence is unavailable"):
        compare_for_suite(docs, "native")


def test_bad_timing_samples_still_fail_and_html_escapes_labels():
    docs = documents()
    docs["pool4"]["all_ranks"][0]["timing"][0]["warm_seconds"]["samples"][0] = float(
        "nan"
    )
    with pytest.raises(ValueError, match="Nonfinite"):
        compare_for_suite(docs, "native")
    docs = documents()
    label = "<script>bad</script>"
    docs[label] = docs.pop("pool4")
    page = render_html(compare_for_suite(docs, "native"))
    assert label not in page
    assert "&lt;script&gt;bad&lt;/script&gt;" in page
