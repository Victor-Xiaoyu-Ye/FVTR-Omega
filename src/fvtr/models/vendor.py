"""Resolve pinned upstream source shipped with the research repository."""

import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
OMEGA_ROOT = ROOT / "third_party" / "omega"
if str(OMEGA_ROOT) not in sys.path:
    sys.path.insert(0, str(OMEGA_ROOT))


def apple_module():
    name = "fvtr_apple_fastvithd"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "third_party" / "apple" / "fastvithd.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
