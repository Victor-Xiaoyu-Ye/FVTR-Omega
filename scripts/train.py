import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import yaml
from torch.distributed.elastic.multiprocessing.errors import record
from fvtr.training.trainer import train


@record
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--stop-after", type=int, default=0)
    a = p.parse_args()
    text = os.path.expandvars(Path(a.config).read_text(encoding="utf-8"))
    if "${" in text:
        raise ValueError("Unresolved environment variable in configuration")
    cfg = yaml.safe_load(text)
    cfg["runtime"]["resume"] = os.getenv("RESUME", "0") == "1"
    train(cfg, a.stop_after)


if __name__ == "__main__":
    main()
