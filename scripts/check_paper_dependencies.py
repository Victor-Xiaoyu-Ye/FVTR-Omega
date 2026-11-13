"""Check paper-evaluation imports; optionally install only missing runtime packages.

No weights, model construction, device allocation or public index override.
The platform's torch/torch-npu/NumPy/CANN and existing packages are never replaced.
"""

import argparse
import importlib
import io
import json
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
PLATFORM = {
    "torch": "torch",
    "numpy": "numpy",
    "Pillow": "PIL",
    "PyYAML": "yaml",
    "torchvision": "torchvision",
    "timm": "timm",
    "packaging": "packaging",
}
RUNTIME = {
    "OpenEXR": ("OpenEXR", ">=3.5,<4", "OpenEXR>=3.5,<4"),
    "scipy": ("scipy.spatial", ">=1.10,<2", None),
    "omegaconf": ("omegaconf", ">=2.3,<3", "omegaconf==2.3.0"),
    "addict": ("addict", ">=2.4,<3", "addict==2.4.0"),
    "einops": ("einops", ">=0.6,<1", "einops==0.8.1"),
    "evo": ("evo.core.trajectory", ">=1.30,<2", "evo==1.38.1"),
    "safetensors": ("safetensors.torch", ">=0.4,<1", "safetensors==0.4.5"),
}
DA3_MODULES = (
    "cfg",
    "model.da3",
    "model.dinov2.dinov2",
    "model.dualdpt",
    "model.cam_enc",
    "model.cam_dec",
    "model.gsdpt",
    "model.gs_adapter",
)


def installed_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def check_compatibility(name):
    """Validate relevant installed dependencies without requiring evo's CLI extras."""
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    checked = {canonicalize_name(x) for x in (*PLATFORM, "antlr4-python3-runtime")}
    for text in metadata.requires(name) or []:
        requirement = Requirement(text)
        if canonicalize_name(requirement.name) not in checked:
            continue
        if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
            continue
        version = installed_version(requirement.name)
        if version is not None and version not in requirement.specifier:
            raise ValueError(
                f"{name} requires {requirement}; installed {requirement.name}=={version}. "
                "Existing packages will not be changed."
            )


def inspect_package(name, module, spec=None):
    version = installed_version(name)
    result = {"package": name, "module": module, "version": version}
    try:
        imported = importlib.import_module(module)
        result["path"] = str(getattr(imported, "__file__", None))
        if name == "OpenEXR":
            # Imath is supplied by the OpenEXR wheel, NOT the unrelated PyPI Imath.
            companion = importlib.import_module("Imath")
            result["companion_paths"] = {"Imath": str(companion.__file__)}
        if spec and version:
            from packaging.specifiers import SpecifierSet

            if version not in SpecifierSet(spec):
                raise ValueError(f"Installed {name}=={version} does not satisfy {spec}")
            check_compatibility(name)
        result["status"] = "passed"
    except Exception as exc:  # noqa: BLE001 -- serialize all import/ABI failures; exit nonzero below
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        if isinstance(exc, ModuleNotFoundError):
            result["missing_import"] = exc.name
    return result


def scipy_install_spec(numpy_version):
    """Known binary releases compatible with the *existing* NumPy; never upgrade it."""
    from packaging.version import Version

    v = Version(numpy_version)
    if Version("1.23.5") <= v < Version("2.5"):
        return "scipy==1.15.3"
    if Version("1.22.4") <= v < Version("2.3"):
        return "scipy==1.13.1"
    if Version("1.21.6") <= v < Version("1.28"):
        return "scipy==1.11.4"
    raise ValueError(
        f"No reviewed SciPy install pin for existing NumPy {v}; keep NumPy unchanged"
    )


def install_plan(records, versions=installed_version):
    """Only absent distributions are candidates; broken/old installed ones stay intact."""
    plan = []
    for name, (_, _, pin) in RUNTIME.items():
        record = records[name]
        if record["status"] == "passed" or record["version"] is not None:
            continue
        if name == "scipy":
            pin = scipy_install_spec(records["numpy"]["version"])
        plan.append(pin)
    omega = records["omegaconf"]
    needs_antlr = (
        "omegaconf==2.3.0" in plan
        or omega.get("missing_import", "").split(".")[0] == "antlr4"
    )
    if needs_antlr and versions("antlr4-python3-runtime") is None:
        plan.append("antlr4-python3-runtime==4.9.3")
    return plan


def pip_command(plan):
    # --no-deps prevents pip from replacing NumPy/torch or pulling evo CLI extras.
    # antlr4's pure-Python sdist uses the already installed build tools.
    return [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--no-input",
        "--no-deps",
        "--no-build-isolation",
        "--only-binary=scipy,OpenEXR",
        *plan,
    ]


def check_functions():
    import numpy as np
    import torch
    from addict import Dict
    from einops import einsum
    from evo.core.trajectory import PosePath3D
    from omegaconf import OmegaConf
    from safetensors.torch import load, save
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    distances = cKDTree(np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])).query(
        np.array([[1.0, 0.0, 0.0], [3.0, 2.0, 0.0]]),
        workers=1,
    )[0]
    np.testing.assert_allclose(distances, [1.0, 2.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(Rotation.identity().as_matrix(), np.eye(3))
    assert PosePath3D(poses_se3=[np.eye(4)]).num_poses == 1
    assert OmegaConf.to_container(OmegaConf.create({"value": 3}))["value"] == 3
    assert Dict(value=3).value == 3
    assert einsum(torch.ones(2, 3), torch.ones(3), "i j, j -> i").tolist() == [3.0, 3.0]
    assert load(save({"x": torch.ones(1)}))["x"].item() == 1


def check_da3_imports():
    source = PROJECT / "third_party/da3/src"
    if not (source / "depth_anything_3/model/da3.py").is_file():
        raise FileNotFoundError(f"Pinned DA3 source missing: {source}")
    sys.path.insert(0, str(source))
    paths = {}
    for suffix in DA3_MODULES:
        module = importlib.import_module(f"depth_anything_3.{suffix}")
        path = Path(module.__file__).resolve()
        if not path.is_relative_to(source.resolve()):
            raise ValueError(f"Different DA3 source already imported: {path}")
        paths[suffix] = str(path)
    return paths


def check_reader():
    """Exercise the actual ScanNet++ JPEG and in-memory EXR decode before models."""
    import numpy as np
    import OpenEXR
    from PIL import Image

    sys.path.insert(0, str(PROJECT / "src"))
    from fvtr.data.mvs_synth import decode_depth
    from fvtr.data.scannetpp import ScanNetPPOnline

    rgb = io.BytesIO()
    Image.fromarray(np.full((2, 3, 3), 127, dtype=np.uint8)).save(rgb, format="JPEG")
    rgb.seek(0)
    assert np.asarray(Image.open(rgb).convert("RGB")).shape == (2, 3, 3)
    depth = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
    with tempfile.TemporaryDirectory(prefix="fvtr-exr-check-") as directory:
        path = Path(directory) / "depth.exr"
        with OpenEXR.File({}, {"Y": depth}) as output:
            output.write(str(path))
        np.testing.assert_array_equal(decode_depth(path.read_bytes(), (2, 3)), depth)
    return {
        "reader": ScanNetPPOnline.__module__,
        "jpeg": "passed",
        "EXR_Y_FLOAT": "passed",
    }


def inspect_environment(require_npu=False):
    records = {name: inspect_package(name, module) for name, module in PLATFORM.items()}
    if require_npu or installed_version("torch-npu") is not None:
        records["torch-npu"] = inspect_package("torch-npu", "torch_npu")
    records.update(
        {
            name: inspect_package(name, module, spec)
            for name, (module, spec, _pin) in RUNTIME.items()
        }
    )
    checks = {}
    if all(record["status"] == "passed" for record in records.values()):
        for name, check in (
            ("geometry_functions", check_functions),
            ("da3_constructor_imports", check_da3_imports),
            ("scannetpp_decode", check_reader),
        ):
            try:
                checks[name] = {"status": "passed", "details": check()}
            except Exception as exc:  # noqa: BLE001 -- diagnostic boundary; failures remain fatal
                checks[name] = {
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
    return {
        "schema": "fvtr-paper-dependencies-v1",
        "python": sys.executable,
        "python_version": sys.version,
        "packages": records,
        "checks": checks,
        "optional_not_required": [
            "e3nn",
            "xformers",
            "gsplat",
            "huggingface-hub",
            "opencv-python",
        ],
        "status": "passed"
        if all(x["status"] == "passed" for x in records.values())
        and len(checks) == 3
        and all(x["status"] == "passed" for x in checks.values())
        else "failed",
    }


def inspect_fresh(require_npu=False):
    """Retry in a new interpreter; failed imports may leave partial module caches."""
    with tempfile.TemporaryDirectory(prefix="fvtr-paper-import-check-") as directory:
        report = Path(directory) / "dependencies.json"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--output",
            str(report),
        ]
        if require_npu:
            command.append("--require-npu")
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if not report.is_file():
            raise RuntimeError(
                f"Fresh import check produced no report: {completed.stderr[-4000:]}"
            )
        result = json.loads(report.read_text(encoding="utf-8"))
        if completed.returncode and result["status"] == "passed":
            raise RuntimeError(
                "Fresh import check exited abnormally despite its report"
            )
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-missing", action="store_true")
    parser.add_argument("--require-npu", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = inspect_environment(args.require_npu)
    installed = []
    if args.install_missing and report["status"] != "passed":
        # Base platform must be healthy before any package installation.
        base = [
            v
            for k, v in report["packages"].items()
            if k not in RUNTIME and v["status"] != "passed"
        ]
        try:
            if base:
                raise ValueError(
                    f"Platform imports require environment repair; refusing installation: {base}"
                )
            installed = install_plan(report["packages"])
            if installed:
                before = {
                    name: installed_version(name) for name in (*PLATFORM, "torch-npu")
                }
                print(
                    json.dumps(
                        {
                            "event": "install_missing_paper_dependencies",
                            "packages": installed,
                            "index": "existing pip configuration",
                            "replace_existing": False,
                        }
                    ),
                    flush=True,
                )
                subprocess.run(pip_command(installed), check=True)
                after = {name: installed_version(name) for name in before}
                if after != before:
                    raise RuntimeError(
                        "Protected platform versions changed during installation"
                    )
                report = inspect_fresh(args.require_npu)
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
            report["status"] = "failed"
            report["installation_error"] = f"{type(exc).__name__}: {exc}"
    report["installed_missing"] = installed
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded, flush=True)
    if report["status"] != "passed":
        raise SystemExit(
            "Paper dependency check failed; installed/broken packages were not upgraded"
        )


if __name__ == "__main__":
    main()
