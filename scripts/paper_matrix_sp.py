"""Native16 SP8 scene latency on the same node and eight timing windows as SP1."""

import argparse
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from torch.utils.data import default_collate

from fvtr.io.artifacts import atomic_json
from fvtr.paper_eval.runner import dataset, environment, load_model
from fvtr.paper_eval.study import CHECKPOINT_SHA
from fvtr.paper_eval.transforms import prepare_batch
from fvtr.parallel import create_scene_parallel
from fvtr.sp_benchmark import benchmark_scene_parallel
from fvtr.training.runtime import Runtime


def main(a):
    torch.set_num_threads(4)
    rt = Runtime("npu")
    result = {
        "replica": rt.rank,
        "status": "failed",
        "timing": [],
        "rows": [],
        "started_unix": time.time(),
    }
    out = Path(a.output) / f"replica{rt.rank}"
    try:
        rt.seed(3407)
        model = load_model("ours", a.cache, a.deps, None).to(rt.device).eval()
        model.requires_grad_(False)
        sp = create_scene_parallel(8, local_world_size=8)
        model.set_scene_parallel(sp)
        data = dataset(a.cache, 16, "auto")
        result["environment"] = environment(rt)
        result.update(
            model="ours_sp8",
            model_identity=CHECKPOINT_SHA,
            views=16,
            content_hw=[1168, 1752],
            scene_parallel_size=8,
            window_sha256=data.window_fingerprint,
        )
        for index in range(8):
            sample = data[index]
            batch, _transform = prepare_batch(
                default_collate([sample]), (1168, 1752), 64
            )
            images = batch["images"][:, sp.frame_slice(16)].clone().to(rt.device)
            measured = benchmark_scene_parallel(
                model,
                images,
                rt,
                sp,
                warmup=a.warmup,
                iterations=a.iterations,
                output_tasks="depth_camera_points",
            )
            result["timing"].append(
                dict(sample_index=index, scene_id=sample["scene_id"], **measured)
            )
            atomic_json(out / "progress.json", result)
            print(f"SP8 timing window {index + 1}/8; rank={rt.rank}", flush=True)
            del images, batch
        result["status"] = "complete"
    except Exception as error:
        result.update(error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        result["finished_unix"] = time.time()
        atomic_json(out / "result.json", result)
        rt.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "deps", "output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iterations", type=int, default=50)
    main(p.parse_args())
