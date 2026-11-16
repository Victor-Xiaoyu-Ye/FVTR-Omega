"""Inference-only public baselines on the archived Table 1 RGB windows."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fvtr.io.artifacts import sha256
from fvtr.paper_eval.runner import run_replica


def load_model(args):
    if args.model == "vggt":
        from fvtr.paper_eval.vggt_adapter import VGGTAdapter

        return VGGTAdapter(args.bundle)
    if args.model == "pi3x":
        from fvtr.paper_eval.pi3_adapter import Pi3XAdapter

        return Pi3XAdapter(args.bundle)
    if args.model == "pi3":
        from fvtr.paper_eval.pi3_original_adapter import Pi3Adapter

        return Pi3Adapter(args.bundle)
    if args.model == "streamvggt":
        from fvtr.paper_eval.streamvggt_adapter import StreamVGGTAdapter

        return StreamVGGTAdapter(args.bundle)
    if args.model == "mapanything":
        from fvtr.paper_eval.mapanything_adapter import MapAnythingAdapter

        return MapAnythingAdapter(args.bundle)
    raise ValueError("Unknown public baseline")


def identity(args, model):
    return {
        "model_identity": sha256(Path(args.bundle) / "model.safetensors"),
        "baseline_identity": model.identity,
        "model_state": "public_pretrained_no_target_domain_finetuning",
        "input_modalities": ["rgb"],
    }


def dataset(args):
    from fvtr.paper_eval.extended_data import ArchivedScanNetWindows

    return ArchivedScanNetWindows(
        args.data_bundle,
        args.views,
        args.source_root,
        backend=args.backend,
        expected_sha256=args.data_sha256,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        choices=["vggt", "mapanything", "pi3x", "pi3", "streamvggt"],
        required=True,
    )
    p.add_argument("--bundle", required=True)
    p.add_argument("--data-bundle", required=True)
    p.add_argument("--data-sha256", required=True)
    p.add_argument("--source-root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--views", type=int, choices=[1, 2, 4, 8, 16], required=True)
    p.add_argument("--content-hw", type=int, nargs=2, default=[1168, 1752])
    p.add_argument("--replica", type=int, required=True)
    p.add_argument("--replicas", type=int, default=8)
    p.add_argument("--device", choices=["npu", "cuda", "cpu"], default="npu")
    p.add_argument("--backend", default="auto")
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--cloud-points", type=int, default=50000)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--quality-only", action="store_true")
    args = p.parse_args()
    if not 0 <= args.replica < args.replicas or min(args.warmup, args.iterations) < 1:
        p.error("Invalid replica/timing configuration")
    if (Path(args.output) / "result.json").exists():
        raise ValueError(
            "Output already contains a result; use a fresh attempt directory"
        )
    result = run_replica(
        args,
        model_loader=load_model,
        identity_callback=identity,
        dataset_loader=dataset,
        patch_multiple=14,
        measure_timing=not args.quality_only,
    )
    print(
        json.dumps(
            {"status": result["status"], "model": args.model, "views": args.views}
        ),
        flush=True,
    )
    if result["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
