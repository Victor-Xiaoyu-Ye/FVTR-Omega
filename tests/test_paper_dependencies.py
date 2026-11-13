"""Missing-only installs must preserve the Ascend platform environment."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

path = Path(__file__).resolve().parents[1] / "scripts/check_paper_dependencies.py"
spec = importlib.util.spec_from_file_location("check_paper_dependencies", path)
deps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deps)


def healthy_records():
    records = {name: {"status": "passed", "version": "1.0"} for name in deps.RUNTIME}
    records["numpy"] = {"status": "passed", "version": "1.26.4"}
    return records


def test_healthy_environment_is_never_reinstalled():
    assert deps.install_plan(healthy_records()) == []


def test_missing_closure_is_explicit_and_keeps_platform_packages():
    records = healthy_records()
    for name in deps.RUNTIME:
        records[name] = {"status": "failed", "version": None}
    plan = deps.install_plan(records, versions=lambda _: None)
    assert "scipy==1.15.3" in plan
    assert "omegaconf==2.3.0" in plan
    assert "antlr4-python3-runtime==4.9.3" in plan
    assert "OpenEXR>=3.5,<4" in plan
    assert len(plan) == 8
    assert not any(
        x.split("==")[0] in {"torch", "torch-npu", "numpy", "torchvision", "e3nn"}
        for x in plan
    )
    command = deps.pip_command(plan)
    assert "--no-deps" in command
    assert "--no-build-isolation" in command
    assert "--upgrade" not in command
    assert not any("index" in x or x.startswith("http") for x in command)
    assert "--only-binary=scipy,OpenEXR" in command


def test_imath_is_checked_as_openexr_companion_not_separate_distribution(monkeypatch):
    class Module:
        __file__ = "/existing/OpenEXR.so"

    def imported(name):
        if name == "Imath":
            raise ModuleNotFoundError("Missing companion", name="Imath")
        return Module()

    monkeypatch.setattr(deps, "installed_version", lambda _: "3.5.1")
    monkeypatch.setattr(deps.importlib, "import_module", imported)
    result = deps.inspect_package("OpenEXR", "OpenEXR", ">=3.5,<4")
    assert result["status"] == "failed"
    assert result["missing_import"] == "Imath"
    records = healthy_records()
    records["OpenEXR"] = result
    assert deps.install_plan(records) == []


def test_installed_but_broken_package_is_not_upgraded():
    records = healthy_records()
    records["einops"] = {"status": "failed", "version": "0.6.0", "error": "old version"}
    records["scipy"] = {"status": "failed", "version": "1.18.1", "error": "numpy ABI"}
    assert deps.install_plan(records) == []


def test_only_missing_antlr_is_added_for_existing_omega():
    records = healthy_records()
    records["omegaconf"] = {
        "status": "failed",
        "version": "2.3.0",
        "missing_import": "antlr4",
    }
    assert deps.install_plan(records, versions=lambda _: None) == [
        "antlr4-python3-runtime==4.9.3"
    ]
    assert deps.install_plan(records, versions=lambda _: "4.8") == []


@pytest.mark.parametrize(
    "version,expected",
    [
        ("1.26.4", "1.15.3"),
        ("2.2.6", "1.15.3"),
        ("1.22.4", "1.13.1"),
        ("1.21.6", "1.11.4"),
    ],
)
def test_scipy_pin_uses_existing_numpy(version, expected):
    assert deps.scipy_install_spec(version) == "scipy==" + expected


@pytest.mark.parametrize("version", ["1.20.0", "2.5.0", "3.0.0"])
def test_unknown_numpy_compatibility_fails_without_upgrade(version):
    with pytest.raises(ValueError, match="keep NumPy unchanged"):
        deps.scipy_install_spec(version)


def test_incompatible_imported_version_is_reported_not_changed(monkeypatch):
    class Module:
        __file__ = "/existing/einops/__init__.py"

    monkeypatch.setattr(deps, "installed_version", lambda _: "0.5.0")
    monkeypatch.setattr(deps.importlib, "import_module", lambda _: Module())
    result = deps.inspect_package("einops", "einops", ">=0.6,<1")
    assert result["status"] == "failed"
    assert result["path"] == Module.__file__
    assert "does not satisfy" in result["error"]


def test_einops_06_is_supported_without_upgrade(monkeypatch):
    class Module:
        __file__ = "/existing/einops/__init__.py"

    monkeypatch.setattr(deps, "installed_version", lambda _: "0.6.0")
    monkeypatch.setattr(deps.importlib, "import_module", lambda _: Module())
    monkeypatch.setattr(deps, "check_compatibility", lambda _: None)
    result = deps.inspect_package("einops", "einops", deps.RUNTIME["einops"][1])
    assert result["status"] == "passed"


def test_post_install_recheck_uses_new_interpreter_and_retains_report(monkeypatch):
    expected = {
        "status": "passed",
        "packages": {"scipy": {"version": "1.15.3", "path": "/installed/scipy"}},
    }

    def run(command, **kwargs):
        assert command[:2] == [deps.sys.executable, str(path)]
        assert "--install-missing" not in command
        assert "--require-npu" in command
        assert kwargs["check"] is False
        Path(command[command.index("--output") + 1]).write_text(
            json.dumps(expected), encoding="utf-8"
        )
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(deps.subprocess, "run", run)
    assert deps.inspect_fresh(True) == expected
