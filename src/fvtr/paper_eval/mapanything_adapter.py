"""Offline MapAnything V1.1 inference under the shared pinhole evaluation protocol."""

import hashlib
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn

MODEL_REPOSITORY = "facebook/map-anything"
MODEL_REVISION = "a1d87e9086706fb9974f3be5a3e3a0ca5401c5aa"
SOURCE_REVISION = "3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9"
DINO_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
WEIGHTS_SHA256 = "981f060c64664dff3272b5f5a823d350abe71a2f144444db4cfc325f3ed5a3a0"
CONFIG_SHA256 = "65701d09d99ed37a21d295f0d138978b3d584ab3bccdbcb4a2853da212b676c5"
SOURCE_DIGESTS = {
    "source": "ab5aac769a8c556be46a48d816e6b386013d71e4f31ff73fe569c7261c68d60a",
    "dinov2": "d5c0d30362498cecc2ab4956c9fdde1b0f96ae440e561e44211575a8d7d04e38",
    "runtime": "396e945feffac2cb2f4fdafe16deee6a5a45d68eac01a3ff1fdf238b9fbccf51",
}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_bundle(root):
    """Verify local weights, config and Python sources; never use an HF cache."""
    root = Path(root).resolve()
    for name, expected in (
        ("config.json", CONFIG_SHA256),
        ("model.safetensors", WEIGHTS_SHA256),
    ):
        if _sha256(root / name) != expected:
            raise ValueError(f"MapAnything SHA256 mismatch: {name}")
    for name, expected in SOURCE_DIGESTS.items():
        folder = root / name
        files = {
            p.relative_to(folder).as_posix(): _sha256(p)
            for p in sorted(folder.rglob("*.py"))
            if ".git" not in p.parts
        }
        payload = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"MapAnything source inventory differs: {name}")
    return {
        "model_repository": MODEL_REPOSITORY,
        "model_revision": MODEL_REVISION,
        "source_revision": SOURCE_REVISION,
        "dino_revision": DINO_REVISION,
        "uniception_version": "0.1.7",
        "weights_sha256": WEIGHTS_SHA256,
        "config_sha256": CONFIG_SHA256,
        "source_digests": dict(SOURCE_DIGESTS),
        "geometry_output": "z_depth_predicted_pinhole_K_w2c",
        "point_protocol": "shared_depth_K_unprojection_not_native_free_ray_points",
    }


@contextmanager
def _local_dino_hub(folder):
    """Route UniCeption's single constructor request to checked local source."""
    original = torch.hub.load

    def load(repo, model, *args, **kwargs):
        if (
            repo != "facebookresearch/dinov2"
            or model != "dinov2_vitg14"
            or args
            or kwargs.get("pretrained") is not False
        ):
            raise ValueError("Unexpected MapAnything torch.hub request")
        return original(str(folder), model, source="local", pretrained=False)

    torch.hub.load = load
    try:
        yield
    finally:
        torch.hub.load = original


def _import_source(root):
    for package, folder in (
        ("mapanything", root / "source"),
        ("uniception", root / "runtime"),
        ("dinov2", root / "dinov2"),
    ):
        loaded = sys.modules.get(package)
        if loaded is not None:
            paths = list(getattr(loaded, "__path__", []))
            if not paths or any(
                not Path(path).resolve().is_relative_to(folder) for path in paths
            ):
                raise ValueError(f"A different {package} source is already imported")
        sys.path.insert(0, str(folder))


def _load_network(root):
    _import_source(root)
    # Upstream imports toggle CUDA TF32; preserve the caller's precision policy.
    tf32 = torch.backends.cuda.matmul.allow_tf32
    xformers = os.environ.get("XFORMERS_DISABLED")
    os.environ["XFORMERS_DISABLED"] = "1"
    try:
        from mapanything.models.mapanything import MapAnything
        from mapanything.utils.geometry import (
            quaternion_to_rotation_matrix,
            recover_pinhole_intrinsics_from_ray_directions,
        )
        from safetensors.torch import load_model

        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        config["encoder_config"]["torch_hub_pretrained"] = False
        with _local_dino_hub(root / "dinov2"):
            network = MapAnything(**config)
        load_model(network, str(root / "model.safetensors"), strict=True, device="cpu")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
        if xformers is None:
            os.environ.pop("XFORMERS_DISABLED", None)
        else:
            os.environ["XFORMERS_DISABLED"] = xformers
    return network, (
        recover_pinhole_intrinsics_from_ray_directions,
        quaternion_to_rotation_matrix,
    )


class MapAnythingAdapter(nn.Module):
    """RGB-only geometry, no resizing, filtering, GT calibration or hidden AMP.

    The metric scale is already applied by upstream forward. Its camera points
    give optical-axis z-depth; its XYZW quaternions describe c2w, inverted here.
    K uses the official resolution-dependent ray-to-pinhole recovery. The common
    evaluator reconstructs points from z/K/w2c, rather than native free-ray points.
    Fixed dense-head batching follows official memory-efficient inference and
    avoids adaptive CUDA memory queries. ``None`` explicitly uses batched heads.
    Injected network/helpers are only for lightweight CPU interface tests.
    """

    def __init__(
        self, bundle=None, *, head_batch_size=1, network=None, geometry_helpers=None
    ):
        super().__init__()
        if head_batch_size is not None and (
            type(head_batch_size) is not int or head_batch_size < 1
        ):
            raise ValueError("head_batch_size must be a positive integer or None")
        self.identity = None
        if network is None:
            root = Path(bundle).resolve()
            self.identity = verify_bundle(root)
            network, geometry_helpers = _load_network(root)
        if geometry_helpers is None:
            raise ValueError("Injected test network requires geometry_helpers")
        self.recover_intrinsics, self.quaternion_rotation = geometry_helpers
        self.network = network.requires_grad_(False).eval()
        self.head_batch_size = head_batch_size
        if self.identity is not None:
            self.identity["head_batch_size"] = head_batch_size
        for name, values in (
            ("mean", [0.485, 0.456, 0.406]),
            ("std", [0.229, 0.224, 0.225]),
        ):
            self.register_buffer(
                name, torch.tensor(values).reshape(1, 1, 3, 1, 1), persistent=False
            )
        self.eval()

    def forward(self, images):
        if (
            images.ndim != 5
            or images.shape[2] != 3
            or min(images.shape) < 1
            or any(x % 14 for x in images.shape[-2:])
        ):
            raise ValueError("MapAnything expects B,V,3,H,W with patch14 padding")
        b, v, _, h, w = images.shape
        normalized = (images - self.mean) / self.std
        views = [
            {"img": normalized[:, i], "data_norm_type": ["dinov2"] * b}
            for i in range(v)
        ]
        raw = self.network(
            views,
            memory_efficient_inference=self.head_batch_size is not None,
            minibatch_size=self.head_batch_size,
        )
        if len(raw) != v:
            raise ValueError("MapAnything output view count differs")
        depths, intrinsics, extrinsics = [], [], []
        with torch.autocast(device_type=images.device.type, enabled=False):
            for item in raw:
                for name, shape in (
                    ("pts3d_cam", (b, h, w, 3)),
                    ("ray_directions", (b, h, w, 3)),
                    ("cam_quats", (b, 4)),
                    ("cam_trans", (b, 3)),
                ):
                    if item[name].shape != shape:
                        raise ValueError(f"MapAnything {name} shape differs; no resize")
                rotation = self.quaternion_rotation(item["cam_quats"].float())
                rt = rotation.transpose(-1, -2)
                translation = -(rt @ item["cam_trans"].float().unsqueeze(-1))
                extrinsics.append(torch.cat((rt, translation), dim=-1))
                depths.append(item["pts3d_cam"][..., 2].float())
                intrinsics.append(
                    self.recover_intrinsics(item["ray_directions"].float())
                )
        return {
            "depth": torch.stack(depths, dim=1),
            "intrinsics": torch.stack(intrinsics, dim=1).float(),
            "extrinsics": torch.stack(extrinsics, dim=1),
            "patch_tokens_per_view": (h // 14) * (w // 14),
        }
