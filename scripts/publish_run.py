import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import Publisher

p = argparse.ArgumentParser()
p.add_argument("--source", required=True)
p.add_argument("--root", action="append", required=True)
p.add_argument("--watch", action="store_true")
p.add_argument("--interval", type=int, default=60)
p.add_argument("--timeout-seconds", type=float, default=300)
a = p.parse_args()
publisher = Publisher(a.source, a.root)
if not a.watch:
    # Launcher finalization must not leave released devices idle indefinitely.
    publisher.close(timeout_seconds=a.timeout_seconds)
    raise SystemExit(0)
while True:
    try:
        publisher.publish()
    except Exception as exc:
        print("[launcher sync retry]", exc, flush=True)
    time.sleep(a.interval)
