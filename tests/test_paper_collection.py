"""Historical allocations cannot veto current results or release peer nodes early."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from test_reconstruction_comparison import measurement

from fvtr.io.artifacts import atomic_json
from fvtr.io.storage import Storage

PROJECT = Path(__file__).resolve().parents[1]
PHASE = "control_dino_native_s3407"


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT / "scripts"))
    import paper_collection
    import paper_suite

    return paper_collection, paper_suite


def write_measurement(root, phase, doc=None):
    run = Path(root) / f"measure_paper_v18_{phase}_test"
    atomic_json(run / "rank_status.json", {"status": "complete"})
    atomic_json(run / "measurement.json", doc or measurement())
    return run


def setup_copies(tmp_path):
    roots = [str(tmp_path / name) for name in ("owner", "new-platform")]
    for root in roots:
        write_measurement(root, PHASE)
    destinations = [str(tmp_path / f"report{i}") for i in range(2)]
    return roots, destinations


def test_new_allocation_defers_one_historical_copy_without_accepting_it(
    tmp_path, modules
):
    _, suite = modules
    roots, destinations = setup_copies(tmp_path)
    write_measurement(roots[0], "native_joint8")
    report = suite.collect(
        "test",
        1,
        tmp_path / "report",
        roots,
        destinations,
        "local",
        required_phase=PHASE,
    )
    assert report["completed_measurements"] == [PHASE]
    assert report["status"] == "partial"
    assert "native_joint8" in report["pending_publication"]
    assert not report["tables"]
    assert not (tmp_path / "report/measurements/native_joint8.json").exists()
    copies = report["publication_checks"]["native_joint8"]["copies"]
    assert [c["state"] for c in copies] == ["available", "missing_status"]
    assert roots[1] in copies[1]["status_path"]
    assert (Path(destinations[0]) / "suite.json").read_bytes() == (
        Path(destinations[1]) / "suite.json"
    ).read_bytes()


@pytest.mark.parametrize("missing", ["rank_status.json", "measurement.json", "both"])
def test_current_phase_always_requires_two_copies(tmp_path, modules, missing):
    _, suite = modules
    roots, destinations = setup_copies(tmp_path)
    run = Path(roots[1]) / f"measure_paper_v18_{PHASE}_test"
    for name in ("rank_status.json", "measurement.json"):
        if missing in (name, "both"):
            (run / name).unlink()
    with pytest.raises(ValueError, match=PHASE):
        suite.collect(
            "test",
            1,
            tmp_path / "report",
            roots,
            destinations,
            "local",
            required_phase=PHASE,
        )
    details = json.loads((tmp_path / "report/collection_status.json").read_text())
    assert details[PHASE]["available_copies"] == 1
    assert not (Path(destinations[0]) / "suite.json").exists()


def test_missing_current_phase_in_both_roots_is_not_pending_success(tmp_path, modules):
    _, suite = modules
    roots, destinations = setup_copies(tmp_path)
    with pytest.raises(ValueError, match="native_joint8"):
        suite.collect(
            "test",
            1,
            tmp_path / "report",
            roots,
            destinations,
            "local",
            required_phase="native_joint8",
        )


def test_historical_conflict_still_fails_with_per_copy_hashes(tmp_path, modules):
    _, suite = modules
    roots, destinations = setup_copies(tmp_path)
    write_measurement(roots[0], "native_joint8", measurement())
    write_measurement(roots[1], "native_joint8", measurement(scale=2))
    with pytest.raises(ValueError, match="conflicting_copies"):
        suite.collect(
            "test",
            1,
            tmp_path / "report",
            roots,
            destinations,
            "local",
            required_phase=PHASE,
        )
    evidence = json.loads((tmp_path / "report/collection_status.json").read_text())
    copies = evidence["native_joint8"]["copies"]
    assert copies[0]["sha256"] != copies[1]["sha256"]


def test_access_failure_is_not_missing_history(tmp_path, modules, monkeypatch):
    _, suite = modules
    roots, destinations = setup_copies(tmp_path)
    original = Storage.object_size

    def denied(self, uri):
        if "native_joint8" in uri:
            raise PermissionError("denied history")
        return original(self, uri)

    monkeypatch.setattr(Storage, "object_size", denied)
    with pytest.raises(PermissionError, match="denied history"):
        suite.collect(
            "test",
            1,
            tmp_path / "report",
            roots,
            destinations,
            "local",
            required_phase=PHASE,
        )


def test_alias_destinations_do_not_count_twice(tmp_path, modules):
    collection, _ = modules
    with pytest.raises(ValueError, match="independent"):
        collection.distinct_roots([str(tmp_path), str(tmp_path) + "/"])


def test_followup_compares_two_new_arms_with_verified_historical_dino(
    tmp_path, modules, monkeypatch
):
    import paper_history
    from test_paper_history import setup_history

    _, suite = modules
    owner, source, doc, pin, _ = setup_history(tmp_path)
    monkeypatch.setattr(paper_history, "DINO_PIN", pin)
    roots = [str(owner), str(tmp_path / "new-platform")]
    destinations = [str(tmp_path / f"report-copy{i}") for i in range(2)]
    for arm in ("dino_pool4", "fastvit_s4"):
        for root in roots:
            write_measurement(root, f"control_{arm}_s3407", doc)
    report = suite.collect(
        "test",
        1,
        tmp_path / "report",
        roots,
        destinations,
        "local",
        required_phase="control_fastvit_s4_s3407",
        plan="controls_followup",
    )
    assert report["tables"] == ["attribution_s3407"]
    assert report["reused_measurements"] == [PHASE]
    assert report["publication_checks"][PHASE]["status"] == "verified_reuse"
    assert report["seeds"] == [3407]
    assert not any("3408" in phase for phase in report["pending"])
    assert report["pending"] == [
        "native_joint8",
        "native_joint4",
        "omega_1v",
        "omega_2v",
        "omega_4v",
        "omega_8v",
    ]
    saved = json.loads((tmp_path / "report/measurements" / f"{PHASE}.json").read_text())
    assert saved == json.loads((source / "measurement.json").read_bytes())
    assert not (Path(roots[1]) / f"measure_paper_v18_{PHASE}_test").exists()
    comparison = json.loads(
        (tmp_path / "report/attribution_s3407/comparison.json").read_text()
    )
    assert set(comparison["summaries"]) == {
        PHASE,
        "control_dino_pool4_s3407",
        "control_fastvit_s4_s3407",
    }


def test_followup_preserves_protocol_rejection_against_historical_dino(
    tmp_path, modules, monkeypatch
):
    import copy

    import paper_history
    from test_paper_history import setup_history

    _, suite = modules
    owner, _, doc, pin, _ = setup_history(tmp_path)
    monkeypatch.setattr(paper_history, "DINO_PIN", pin)
    roots = [str(owner), str(tmp_path / "new-platform")]
    candidate = copy.deepcopy(doc)
    candidate["quality"]["2v"]["protocol"]["min_valid_fraction"] = 0.25
    for arm, value in (("dino_pool4", doc), ("fastvit_s4", candidate)):
        for root in roots:
            write_measurement(root, f"control_{arm}_s3407", value)
    with pytest.raises(ValueError, match="quality protocol"):
        suite.collect(
            "test",
            1,
            tmp_path / "report",
            roots,
            [str(tmp_path / "report-copy0"), str(tmp_path / "report-copy1")],
            "local",
            required_phase="control_fastvit_s4_s3407",
            plan="controls_followup",
        )


def test_completed_pool4_reused_across_allocations_with_hardware_quality_report(
    tmp_path, modules, monkeypatch
):
    import copy
    import hashlib
    import shutil

    import paper_history
    from test_paper_history import setup_history

    _, suite = modules
    owner, source, doc, pin, _ = setup_history(tmp_path)
    monkeypatch.setattr(paper_history, "DINO_PIN", pin)
    pool_source = owner / "reviewed_pool4"
    shutil.copytree(source, pool_source)
    pool_doc = copy.deepcopy(doc)
    pool_doc["environment"]["device_name"] = "Ascend910B2"
    for record in pool_doc["all_ranks"]:
        record["environment"]["device_name"] = "Ascend910B2"
    raw = json.dumps(pool_doc, sort_keys=True).encode()
    (pool_source / "measurement.json").write_bytes(raw)
    pool_pin = {
        **pin,
        "phase": "control_dino_pool4_s3407",
        "run": pool_source.name,
        "measurement_sha256": hashlib.sha256(raw).hexdigest(),
    }
    monkeypatch.setattr(paper_history, "POOL4_PIN", pool_pin)
    roots = [str(owner), str(tmp_path / "new-platform")]
    fast = "control_fastvit_s4_s3407"
    for root in roots:
        write_measurement(root, fast, pool_doc)
    report = suite.collect(
        paper_history.POOL4_SUITE,
        1,
        tmp_path / "report",
        roots,
        [str(tmp_path / "copy0"), str(tmp_path / "copy1")],
        "local",
        measurement_id="test",
        required_phase=fast,
        plan="controls_followup",
        reuse_pool4=True,
    )
    assert report["reused_measurements"] == [PHASE, pool_pin["phase"]]
    assert report["pending_timing_comparisons"] == ["attribution_s3407"]
    assert report["comparison_status"] == "timing_pending"
    assert pool_pin["phase"] in report["completed_measurements"]
    assert not (Path(roots[1]) / pool_source.name).exists()
    table = json.loads(
        (tmp_path / "report/attribution_s3407/comparison.json").read_text()
    )
    assert table["summaries"][fast]["2v"]["speedup_vs_baseline_p50"] is None
    assert table["summaries"][fast]["2v"]["quality"]["depth_absrel"] == 0.2


def test_pool4_reuse_rejects_unrelated_suite_before_publication(tmp_path, modules):
    _, suite = modules
    with pytest.raises(ValueError, match="belongs to suite"):
        suite.collect(
            "unrelated",
            1,
            tmp_path / "report",
            [str(tmp_path / "owner"), str(tmp_path / "platform")],
            [str(tmp_path / "a"), str(tmp_path / "b")],
            "local",
            plan="controls_followup",
            reuse_pool4=True,
        )
    assert not (tmp_path / "a").exists()


def test_pool4_alone_produces_compression_table_without_claiming_fastvit_complete(
    tmp_path, modules, monkeypatch
):
    import paper_history
    from test_paper_history import setup_history

    _, suite = modules
    owner, _, doc, pin, _ = setup_history(tmp_path)
    monkeypatch.setattr(paper_history, "DINO_PIN", pin)
    roots = [str(owner), str(tmp_path / "new-platform")]
    for root in roots:
        write_measurement(root, "control_dino_pool4_s3407", doc)
    report = suite.collect(
        "test",
        1,
        tmp_path / "report",
        roots,
        [str(tmp_path / "report-copy0"), str(tmp_path / "report-copy1")],
        "local",
        required_phase="control_dino_pool4_s3407",
        plan="controls_followup",
    )
    assert report["tables"] == ["attribution_s3407"]
    assert report["status"] == "partial"
    assert "control_fastvit_s4_s3407" in report["pending"]
    comparison = json.loads(
        (tmp_path / "report/attribution_s3407/comparison.json").read_text()
    )
    assert set(comparison["summaries"]) == {PHASE, "control_dino_pool4_s3407"}


def synchronized_nodes(tmp_path, modules, monkeypatch, action, storage=None):
    collection, _ = modules
    barrier = threading.Barrier(3)
    import wait_launch_ready

    monkeypatch.setattr(wait_launch_ready, "wait_ready", lambda *a: barrier.wait(5))
    destinations = [str(tmp_path / f"published{i}") for i in range(2)]
    identity = {
        "suite": "test",
        "measurement_id": "test",
        "phase": PHASE,
        "attempt": "fresh",
    }

    def run(node):
        return collection.synchronized_collect(
            action,
            storage or Storage("local", retries=1),
            destinations,
            tmp_path / f"node{node}",
            identity,
            node,
            3,
            24,
            timeout=2,
            poll_seconds=0.01,
        )

    return run, destinations


def test_peers_wait_until_report_and_both_markers_are_published(
    tmp_path, modules, monkeypatch
):
    entered, release = threading.Event(), threading.Event()
    calls = []

    def action():
        calls.append(1)
        entered.set()
        assert release.wait(4)
        return {"status": "partial", "completed_measurements": [PHASE]}

    run, destinations = synchronized_nodes(tmp_path, modules, monkeypatch, action)
    with ThreadPoolExecutor(3) as pool:
        futures = [pool.submit(run, node) for node in range(3)]
        assert entered.wait(4)
        assert not any(f.done() for f in futures)
        release.set()
        results = [f.result(timeout=5) for f in futures]
    assert calls == [1]
    assert results[0] == results[1] == results[2]
    for root in destinations:
        marker = Path(root) / "collection-sync/fresh" / PHASE / "result.json"
        assert json.loads(marker.read_text()) == results[0]


def test_node0_error_is_broadcast_and_no_peer_proceeds(tmp_path, modules, monkeypatch):
    def action():
        raise ValueError("current copies disagree")

    run, _ = synchronized_nodes(tmp_path, modules, monkeypatch, action)
    with ThreadPoolExecutor(3) as pool:
        futures = [pool.submit(run, node) for node in range(3)]
        for future in futures:
            with pytest.raises(
                (ValueError, RuntimeError), match="current copies disagree"
            ):
                future.result(timeout=5)


def test_second_destination_failure_cannot_release_a_peer(
    tmp_path, modules, monkeypatch
):
    class BrokenStorage(Storage):
        def copy(self, source, destination):
            if "published1" in destination:
                raise OSError("second destination unavailable")
            return super().copy(source, destination)

    run, _ = synchronized_nodes(
        tmp_path,
        modules,
        monkeypatch,
        lambda: {"status": "partial"},
        BrokenStorage("local", retries=1),
    )
    with ThreadPoolExecutor(3) as pool:
        futures = [pool.submit(run, node) for node in range(3)]
        for future in futures:
            with pytest.raises(
                (IOError, RuntimeError), match="second destination unavailable"
            ):
                future.result(timeout=5)


def test_real_ready_guard_rejects_reused_collection_attempt(tmp_path, modules):
    collection, _ = modules
    calls = []

    def action():
        calls.append(1)
        return {"status": "partial"}

    args = (
        action,
        Storage("local", retries=1),
        [str(tmp_path / f"dest{i}") for i in range(2)],
        tmp_path / "node0",
        {"suite": "test", "phase": PHASE, "attempt": "once"},
        0,
        1,
        8,
    )
    assert collection.synchronized_collect(*args)["status"] == "complete"
    with pytest.raises(ValueError, match="fresh PAPER_ATTEMPT_ID"):
        collection.synchronized_collect(*args)
    assert calls == [1]


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_collection_timeout_must_be_bounded(tmp_path, modules, timeout):
    collection, _ = modules
    with pytest.raises(ValueError, match="positive and finite"):
        collection.synchronized_collect(
            lambda: None,
            Storage("local"),
            [],
            tmp_path,
            {},
            0,
            3,
            24,
            timeout,
        )
