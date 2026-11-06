"""Stage fresh initialization, or recover its small identity on exact resume."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import atomic_json, validate_checkpoint_pointer
from fvtr.io.inference_checkpoint import prepare_inference_checkpoint
from fvtr.io.storage import Storage, join


def prepare(
    storage,
    source_roots,
    run_roots,
    cache,
    expected_sha256,
    *,
    resume=False,
    alias="final",
):
    if not resume:
        return prepare_inference_checkpoint(
            storage, source_roots, alias, cache, expected_sha256
        )
    errors = []
    for root in run_roots:
        try:
            run = json.loads(storage.read_control(join(root, "run.json")))
            contract = run["contract"]
            digest = hashlib.sha256(
                json.dumps(contract, sort_keys=True).encode()
            ).hexdigest()
            if digest != run["contract_sha256"] or contract.get("schema") not in (
                "fvtr-training-v9",
                "fvtr-training-v10",
                "fvtr-training-v11",
                "fvtr-training-v12",
            ):
                raise ValueError("Resume run contract identity differs")
            initialization = contract["initialization"]
            if initialization.get("schema") != "fvtr-full-model-init-v1":
                raise ValueError("Resume run did not use full model initialization")
            pointer = initialization["source_pointer"]
            validate_checkpoint_pointer(pointer, pointer["contract_sha256"])
            if pointer["sha256"] != expected_sha256:
                raise ValueError("Resume initialization differs from configured source")
            # Exact training restoration uses this run's checkpoint. The original
            # source payload is deliberately not needed or downloaded here.
            return dict(
                schema="fvtr-inference-source-v1",
                roots=source_roots,
                alias=alias,
                pointer=pointer,
                path=str(Path(cache).resolve() / (pointer["sha256"] + ".pt")),
            )
        except Exception as exc:
            errors.append(dict(root=root, error=str(exc)))
    raise IOError(f"Cannot recover full initialization identity for resume: {errors}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", action="append", required=True)
    parser.add_argument("--run-root", action="append", default=[])
    parser.add_argument("--resume", type=int, choices=(0, 1), default=0)
    parser.add_argument("--pointer", default="final")
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--backend", default="auto")
    args = parser.parse_args()
    receipt = prepare(
        Storage(args.backend),
        args.source_root,
        args.run_root,
        args.cache,
        args.expected_sha256,
        resume=bool(args.resume),
        alias=args.pointer,
    )
    atomic_json(args.receipt, receipt)
    print(
        "Full-model source identity prepared"
        + (
            " from resumed run; original payload not required"
            if args.resume
            else "; SHA256 verified"
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
