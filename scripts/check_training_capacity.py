"""Run a disposable capacity probe; never creates a training checkpoint."""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import yaml
from torch.distributed.elastic.multiprocessing.errors import record

from fvtr.training.capacity import probe


@record
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    text = os.path.expandvars(Path(args.config).read_text(encoding="utf-8"))
    if "${" in text:
        raise ValueError("Unresolved capacity config variable")
    probe(yaml.safe_load(text), args.output)


if __name__ == "__main__":
    main()
