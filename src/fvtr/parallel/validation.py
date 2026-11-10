"""Reusable tiny float32 SP equivalence gate; NOT full-model capacity evidence."""

import copy
import io

import torch
from torch import nn
from torch.nn import functional as F

from fvtr.detail_losses import CONFIG as DETAIL
from fvtr.losses import reconstruction_loss
from fvtr.parallel import SceneParallelContext, gather_frames, shard_scene_batch
from fvtr.quality_losses import CONFIG as QUALITY
from fvtr.sp_losses import reconstruction_loss_sp

# The fvtr loss import above registers the pinned vendor source first.
from vggt_omega.utils.pose_enc import encoding_to_camera  # isort: skip


WEIGHTS = {
    "depth": 1.0,
    "camera": 0.7,
    "gradient": 0.13,
    "point": 0.3,
    "detail": DETAIL,
    "quality": QUALITY,
}


def scene_fixture(scene, views=8):
    h = w = 16
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    samples = []
    for b in range(2):
        generator = torch.Generator().manual_seed(1907 + scene * 31 + b)
        depth = torch.stack(
            [
                1.2 + 0.008 * xx + 0.01 * yy + 0.03 * v + 0.2 * scene + (xx >= 8) * 0.3
                for v in range(views)
            ]
        )
        camera = torch.eye(4).repeat(views, 1, 1)
        for v in range(views):
            angle = torch.tensor(0.4 * scene + 0.2 * b + 0.025 * v)
            c, s = angle.cos(), angle.sin()
            camera[v, :2, :2] = torch.stack([c, -s, s, c]).reshape(2, 2)
            camera[v, :3, 3] = torch.tensor(
                [10 * scene + 3 * b + 0.07 * v, -4 * scene + 0.02 * v, 2.0 + 0.01 * v]
            )
        counts = (
            [256, 200, 100, 20, 256, 0, 120, 180]
            if b == 0
            else [0, 0, 0, 0, 120, 90, 256, 256]
        )
        valid = torch.zeros(views, h, w, dtype=torch.bool)
        for v in range(views):
            valid[v].view(-1)[: counts[v % 8]] = True
            if v % 2:
                valid[v, ::3, ::3] = False
        k = torch.tensor([[20.0, 0, 8], [0, 18.0, 8], [0, 0, 1]])
        samples.append(
            {
                "images": torch.rand(views, 3, h, w, generator=generator),
                "depth": depth,
                "valid": valid,
                "intrinsics": k.repeat(views, 1, 1),
                "camera_to_world": camera,
                "scene_id": f"scene-{scene}-batch-{b}",
                "frame_ids": [f"{scene}-{b}-{v}" for v in range(views)],
                "frame_indices": torch.arange(views) * 3 + 71,
                "reference_index": 0,
                "sample_index": scene * 2 + b,
                "content_rect": torch.tensor([0, 0, h, w]),
            }
        )
    return torch.utils.data.default_collate(samples)


class TinySceneModel(nn.Module):
    """Local encoder/dense heads around a replicated full-token/full-pose backend."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(3, 6)
        self.qkv = nn.Linear(6, 18)
        self.backend = nn.Linear(6, 6)
        self.camera = nn.Linear(6, 9)
        self.dense = nn.Linear(6, 1)
        self.coarse = nn.Linear(6, 1)

    def forward(self, images, parallel):
        b, v, _, h, w = images.shape
        feature = self.encoder(images.permute(0, 1, 3, 4, 2)).tanh()
        compact = (
            F.adaptive_avg_pool2d(
                feature.permute(0, 1, 4, 2, 3).reshape(b * v, 6, h, w), (2, 2)
            )
            .reshape(b, v, 6, 4)
            .transpose(-1, -2)
        )
        full = gather_frames(compact, parallel)
        flat = full.flatten(1, 2)
        q, k, value = self.qkv(flat).chunk(3, dim=-1)
        mixed = self.backend((q @ k.transpose(-1, -2) / 6**0.5).softmax(-1) @ value)
        mixed = (mixed + flat).reshape(b, v * parallel.size, 4, 6)
        prefix = mixed.mean(2)
        # Full-scene prefix interaction BEFORE slicing is essential for cameras.
        raw_pose = self.camera(prefix + prefix.mean(1, keepdim=True))
        quat_offset = raw_pose.new_tensor([0, 0, 0, 1])
        pose = torch.cat(
            [
                raw_pose[..., :3] * 0.05,
                raw_pose[..., 3:7] * 0.1 + quat_offset,
                raw_pose[..., 7:] * 0.03 + 1.0,
            ],
            -1,
        )
        selection = parallel.frame_slice(v * parallel.size)
        pose = pose[:, selection]
        local = feature + mixed[:, selection].mean(2)[:, :, None, None, :]
        extrinsics, intrinsics = encoding_to_camera(pose, (h, w))
        return {
            "depth": F.softplus(self.dense(local)[..., 0]) + 0.2,
            "quality_coarse_depth": F.softplus(self.coarse(local)[..., 0]) + 0.2,
            "pose_enc": pose,
            "extrinsics": extrinsics,
            "intrinsics": intrinsics,
        }


def assert_close_report(left, right, report, key, *, rtol=1e-4, atol=1e-5):
    difference = (left.detach() - right.detach()).abs().max().item()
    report[key] = max(report.get(key, 0.0), difference)
    torch.testing.assert_close(
        left,
        right,
        rtol=rtol,
        atol=atol,
        msg=lambda message: f"{key}; max_abs={difference:.9g}\n{message}",
    )


def _reference_step(model, batches, weights):
    outputs = [model(batch["images"], SceneParallelContext()) for batch in batches]
    values = [
        reconstruction_loss(p, b, weights, pose_metrics=True)
        for p, b in zip(outputs, batches)
    ]
    loss = torch.stack([value[0] for value in values]).mean()
    # Keep the unused coarse branch in the graph for per-component DDP checks.
    loss = loss + sum(p["quality_coarse_depth"].sum() * 0 for p in outputs)
    return loss, outputs, values


def _device_batch(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def _cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu_tree(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_cpu_tree(v) for v in value)
    return value


def _equal_tree(left, right):
    if torch.is_tensor(left):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _equal_tree(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            _equal_tree(a, b)
    else:
        assert left == right


def _compare_resume(left, right, differences, path="resume/optimizer"):
    if torch.is_tensor(left):
        # Attention key-bias is a softmax-invariant direction: ~1e-10 reduction
        # roundoff can be amplified by Adam's 1e-8 epsilon. Keep real biases and
        # report the drift rather than removing such coordinates from the test.
        parameter = path.startswith("resume/parameter")
        assert_close_report(
            left,
            right,
            differences,
            path,
            rtol=1e-5 if parameter else 1e-6,
            atol=1e-6 if parameter else 1e-8,
        )
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _compare_resume(left[key], right[key], differences, f"{path}/{key}")
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for i, (a, b) in enumerate(zip(left, right)):
            _compare_resume(a, b, differences, f"{path}/{i}")
    else:
        assert left == right


def check_fixture(parallel, runtime):
    """Run on every initialized rank; return rank-local JSON-safe max differences.

    The reference independently evaluates ALL DP scenes with ordinary SP1 loss.
    DDP uses the full global world, never merely a scene group. This intentionally
    exercises the real gather adjoint and loss collective, Adam and serialization.
    Only runtime.device is required. Caller owns process-group lifetime/receipts.
    """
    device = runtime.device
    torch.manual_seed(417)
    model = TinySceneModel().to(device)
    reference = copy.deepcopy(model)
    ddp_args = {} if device.type == "cpu" else {"device_ids": [device.index]}
    distributed = nn.parallel.DistributedDataParallel(model, **ddp_args)
    cpu = scene_fixture(parallel.scene_rank)
    local = _device_batch(shard_scene_batch(cpu, parallel), device)
    all_batches = [
        _device_batch(scene_fixture(s), device) for s in range(parallel.scene_world)
    ]
    differences = {}
    variants = {
        "depth": {"depth": 1, "camera": 0, "gradient": 0},
        "camera": {"depth": 0, "camera": 1, "gradient": 0},
        "gradient": {"depth": 0, "camera": 0, "gradient": 1},
        "point": {"depth": 0, "camera": 0, "gradient": 0, "point": 1},
        "detail": {"depth": 0, "camera": 0, "gradient": 0, "detail": DETAIL},
        "quality": {"depth": 0, "camera": 0, "gradient": 0, "quality": QUALITY},
        "combined": WEIGHTS,
    }
    for name, weights in variants.items():
        distributed.zero_grad(set_to_none=True)
        reference.zero_grad(set_to_none=True)
        prediction = distributed(local["images"], parallel)
        loss, metrics, target = reconstruction_loss_sp(
            prediction, local, weights, pose_metrics=True, parallel=parallel
        )
        loss = loss + prediction["quality_coarse_depth"].sum() * 0
        expected_loss, expected_outputs, expected_values = _reference_step(
            reference, all_batches, weights
        )
        own_loss, own_metrics, own_target = expected_values[parallel.scene_rank]
        selection = parallel.frame_slice(8)
        if name == "combined":
            for key, value in prediction.items():
                assert_close_report(
                    value,
                    expected_outputs[parallel.scene_rank][key][:, selection],
                    differences,
                    f"output/{key}",
                    rtol=1e-5,
                    atol=1e-6,
                )
            for key, value in target.items():
                expected = (
                    own_target[key] if key == "scale" else own_target[key][:, selection]
                )
                assert_close_report(
                    value.float(),
                    expected.float(),
                    differences,
                    f"target/{key}",
                    rtol=1e-5,
                    atol=1e-6,
                )
        assert_close_report(loss, own_loss, differences, f"loss/{name}")
        assert metrics.keys() == own_metrics.keys()
        for key in metrics:
            assert_close_report(
                metrics[key], own_metrics[key], differences, f"metric/{key}"
            )
        loss.backward()
        expected_loss.backward()
        for (key, parameter), (_, expected) in zip(
            model.named_parameters(), reference.named_parameters()
        ):
            assert parameter.grad is not None and expected.grad is not None, key
            assert_close_report(
                parameter.grad, expected.grad, differences, f"gradient/{name}/{key}"
            )

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    reference_optimizer = torch.optim.AdamW(
        reference.parameters(), lr=3e-4, weight_decay=0.01
    )
    resumed, resumed_optimizer = None, None
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        reference_optimizer.zero_grad(set_to_none=True)
        prediction = distributed(local["images"], parallel)
        loss = reconstruction_loss_sp(prediction, local, WEIGHTS, parallel=parallel)[0]
        expected_loss = _reference_step(reference, all_batches, WEIGHTS)[0]
        loss.backward()
        expected_loss.backward()
        for (key, parameter), (_, expected) in zip(
            model.named_parameters(), reference.named_parameters()
        ):
            assert_close_report(
                parameter.grad, expected.grad, differences, f"adam_gradient/{key}"
            )
        optimizer.step()
        reference_optimizer.step()
        for (key, parameter), (_, expected) in zip(
            model.named_parameters(), reference.named_parameters()
        ):
            assert_close_report(
                parameter,
                expected,
                differences,
                f"adam_parameter/{key}",
                rtol=1e-5,
                atol=1e-6,
            )
        if step == 0:
            stream = io.BytesIO()
            torch.save(
                {
                    "model": _cpu_tree(model.state_dict()),
                    "optimizer": _cpu_tree(optimizer.state_dict()),
                    "step": step + 1,
                    "rng": torch.get_rng_state(),
                },
                stream,
            )
            stream.seek(0)
            saved = torch.load(stream, map_location="cpu", weights_only=False)
            other = copy.deepcopy(model)
            other.load_state_dict(saved["model"])
            resumed = nn.parallel.DistributedDataParallel(other, **ddp_args)
            resumed_optimizer = torch.optim.AdamW(
                other.parameters(), lr=3e-4, weight_decay=0.01
            )
            resumed_optimizer.load_state_dict(saved["optimizer"])
            _equal_tree(
                _cpu_tree(model.state_dict()), _cpu_tree(resumed.module.state_dict())
            )
            _equal_tree(
                _cpu_tree(optimizer.state_dict()),
                _cpu_tree(resumed_optimizer.state_dict()),
            )
            assert saved["step"] == 1 and torch.equal(
                saved["rng"], torch.get_rng_state()
            )
        else:
            resumed_optimizer.zero_grad(set_to_none=True)
            resumed_prediction = resumed(local["images"], parallel)
            resumed_loss = reconstruction_loss_sp(
                resumed_prediction, local, WEIGHTS, parallel=parallel
            )[0]
            assert_close_report(
                resumed_loss, loss, differences, "resume/loss", rtol=1e-6, atol=1e-8
            )
            resumed_loss.backward()
            resumed_optimizer.step()
            _compare_resume(
                _cpu_tree(model.state_dict()),
                _cpu_tree(resumed.module.state_dict()),
                differences,
                "resume/parameter",
            )
            _compare_resume(
                _cpu_tree(optimizer.state_dict()),
                _cpu_tree(resumed_optimizer.state_dict()),
                differences,
            )
    from .omega_validation import check_omega_blocks

    omega = check_omega_blocks(parallel, runtime)
    return {
        "status": "passed",
        "omega_local_query": omega,
        "fixture": "tiny_float32_not_capacity",
        "sp_size": parallel.size,
        "global_rank": parallel.global_rank,
        "scene_rank": parallel.scene_rank,
        "scene_world": parallel.scene_world,
        "reference_rank": parallel.reference_rank,
        "local_frame_positions": local["local_frame_positions"],
        "gradient_rtol": 1e-4,
        "gradient_atol": 1e-5,
        "parameter_rtol": 1e-5,
        "parameter_atol": 1e-6,
        "steps": 3,
        "checkpoint_restore_exact": True,
        "resume_state_rtol": 1e-6,
        "resume_state_atol": 1e-8,
        "resume_parameter_rtol": 1e-5,
        "resume_parameter_atol": 1e-6,
        "resume_continuation_exact": all(
            v == 0 for k, v in differences.items() if k.startswith("resume/")
        ),
        "max_abs_differences": differences,
    }
