import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.configuration import load_config
from fvtr.training.trainer import train


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--stop-after", type=int, default=0)
    p.add_argument(
        "--set",
        action="append",
        default=[],
        help="Explicit dotted.key=value config override",
    )
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    cfg["runtime"]["resume"] = os.getenv("RESUME", "0") == "1"
    train(cfg, a.stop_after)


if __name__ == "__main__":
    main()
