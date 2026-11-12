"""Recovery CLI separates the new native16 snapshot from existing anchor data."""

import sys
from pathlib import Path

import prepare_multiframe_inputs as cli
import pytest
import yaml

TEMPLATE = Path(__file__).resolve().parents[1] / "configs/scannetpp_main16_v17.yaml"


def arguments(tmp_path):
    return [
        "prepare_multiframe_inputs.py",
        "--root",
        str(tmp_path / "new-owner"),
        "--root",
        str(tmp_path / "new-mirror"),
        "--local",
        str(tmp_path / "new-cache"),
        "--parent-root",
        str(tmp_path / "parent-owner"),
        "--parent-local",
        str(tmp_path / "parent-cache"),
        "--attempt-id",
        "recovery01",
        "--config-template",
        str(TEMPLATE),
        "--config-output",
        str(tmp_path / "config.yaml"),
    ]


@pytest.mark.parametrize("case", ["same_root", "same_local", "no_opt_in", "not_16v"])
def test_invalid_recovery_fails_before_parent_io(tmp_path, monkeypatch, case):
    args = arguments(tmp_path)
    args += ["--reuse-root", str(tmp_path / "old-owner")]
    if case != "no_opt_in":
        args.append("--geometry-recovery")
    if case == "same_root":
        args[args.index("--reuse-root") + 1] = str(tmp_path / "new-owner") + "/"
    elif case == "same_local":
        args += ["--reuse-local", str(tmp_path / "new-cache")]
    elif case == "not_16v":
        config = yaml.safe_load(TEMPLATE.read_text(encoding="utf-8"))
        config["data"]["views"] = 8
        config["data"]["window_policy"] = cli.EIGHT_POLICY
        path = tmp_path / "eight.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        args[args.index("--config-template") + 1] = str(path)
    monkeypatch.setattr(sys, "argv", args)

    def unexpected(*_args, **_kwargs):
        pytest.fail("Parent I/O started before recovery arguments were validated")

    monkeypatch.setattr(cli, "stage_parent", unexpected)
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


def test_native16_recovery_reuses_reviewed_anchors_without_rebuilding(
    tmp_path, monkeypatch
):
    four, eight = tmp_path / "four", tmp_path / "eight"
    monkeypatch.setenv("FVTR_FOUR_INPUT", str(four))
    monkeypatch.setenv("FVTR_EIGHT_INPUT", str(eight))
    args = arguments(tmp_path) + [
        "--geometry-recovery",
        "--reuse-root",
        str(tmp_path / "old-owner"),
        "--reuse-root",
        str(tmp_path / "old-mirror"),
        "--reuse-local",
        str(tmp_path / "old-cache"),
        "--anchor-local",
        str(four),
        "--anchor-root",
        str(tmp_path / "four-owner"),
        "--anchor-root",
        str(tmp_path / "four-mirror"),
        "--eight-anchor-local",
        str(eight),
        "--eight-anchor-root",
        str(tmp_path / "eight-owner"),
        "--eight-anchor-root",
        str(tmp_path / "eight-mirror"),
        "--nodes",
        "8",
        "--node-rank",
        "3",
    ]
    monkeypatch.setattr(sys, "argv", args)
    source = tmp_path / "parent-cache"
    monkeypatch.setattr(cli, "stage_parent", lambda *_args: source)
    calls = []

    def prepare(roots, local, parent, **kwargs):
        calls.append((roots, local, parent, kwargs))
        return {"verified": True}

    monkeypatch.setattr(cli, "prepare_inputs", prepare)
    anchor_calls = []

    def reuse_anchor(*args, **kwargs):
        anchor_calls.append(kwargs["views"])
        return prepare(*args, **kwargs)

    monkeypatch.setattr(cli, "stage_anchors", reuse_anchor)
    written = []
    monkeypatch.setattr(cli, "write_config", lambda *args: written.append(args))
    cli.main()
    assert [c[3]["views"] for c in calls] == [4, 8, 16]
    assert anchor_calls == [4, 8]
    assert all(c[2] == source and c[3]["node_rank"] == 3 for c in calls)
    assert all("recovery_roots" not in c[3] for c in calls[:2])
    assert calls[2][3]["recovery_roots"] == [
        str(tmp_path / "old-owner"),
        str(tmp_path / "old-mirror"),
    ]
    assert calls[2][3]["recovery_local"] == str(tmp_path / "old-cache")
    assert len(written) == 1 and written[0][2] == str(tmp_path / "new-cache")
