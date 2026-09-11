"""Explicit opt-in extensions around the unchanged low-resolution baseline."""

import json
import torch
from torch import nn
import torch.nn.functional as F

from .hybrid import FastViTHDOmega
from .extensions.memory import (
    HighResMemory,
    HighResRefinement,
    MemoryDepthQueries,
    fourier_coordinates,
)
from .extensions.routing import (
    camera_roles,
    metadata_for,
    run_aggregator,
    geometry_heads,
)
from .extensions.cache import InferenceCache
from vggt_omega.utils.pose_enc import encoding_to_camera


class ResearchFastViTHDOmega(FastViTHDOmega):
    def __init__(self, config):
        if config.get("scene_parallel_size", 1) != 1 or config.get(
            "high_res_memory", False
        ):
            raise ValueError(
                "Use runtime.scene_parallel and model.extensions.highres_memory for research features"
            )
        super().__init__(dict(config, high_res_memory=False, scene_parallel_size=1))
        self.extension_config = config["extensions"]
        cfg = self.extension_config
        if cfg.get("encoder_norm", "frozen_stats") != "frozen_stats":
            raise ValueError(
                "Research runs keep pretrained BN statistics fixed for SP equivalence"
            )
        if not cfg.get("enabled", False):
            raise ValueError("Use the baseline factory when extensions are disabled")
        self.fvtr = cfg.get("fvtr", {})
        self.scene_count = int(cfg.get("scene_tokens", 0))
        if self.scene_count < 0:
            raise ValueError("Scene token count cannot be negative")
        if self.fvtr.get("enabled", False):
            if not 1 <= self.fvtr.get("front_layers", 4) <= 4:
                raise ValueError(
                    "Cacheable prefix must end before Omega's first cached head layer (index 4)"
                )
            if self.fvtr.get("tail_attention", "temporal") not in (
                "global",
                "temporal",
                "scene",
            ):
                raise ValueError("Unsupported FVTR tail attention")
            if self.fvtr.get("tail_attention") == "scene" and not self.scene_count:
                raise ValueError("Scene tail requires scene tokens")
        self.scene_tokens = (
            nn.Parameter(torch.randn(1, 1, self.scene_count, 1024) * 0.001)
            if self.scene_count
            else None
        )
        self.view_time_position = (
            nn.Linear(2 + 4 * 8, 1024) if self.fvtr.get("enabled", False) else None
        )
        if self.view_time_position is not None:
            nn.init.normal_(self.view_time_position.weight, std=0.001)
            nn.init.zeros_(self.view_time_position.bias)
        memory = cfg.get("highres_memory", {})
        self.memory = (
            HighResMemory(
                dim=memory.get("dim", 256),
                counts=memory.get("tokens_per_stage", (32, 64)),
                layers=memory.get("layers", 2),
            )
            if memory.get("enabled", False)
            else None
        )
        refine = cfg.get("refinement", {}).get("enabled", False)
        aux = cfg.get("memory_aux", {}).get("enabled", False)
        if (refine or aux) and self.memory is None:
            raise ValueError(
                "Refinement and query supervision require high-resolution memory"
            )
        self.refinement = HighResRefinement(self.memory.dim) if refine else None
        self.query_decoder = MemoryDepthQueries(self.memory.dim) if aux else None
        self.prefix = (
            17 + self.scene_count + (sum(self.memory.counts) if self.memory else 0)
        )
        cache = cfg.get("cache", {})
        self.inference_cache = (
            InferenceCache(
                cache.get("max_entries", 16), cache.get("max_bytes", 512 * 1024**2)
            )
            if cache.get("enabled", False)
            else None
        )
        self.train(self.training)

    def train(self, mode=True):
        if getattr(self, "inference_cache", None) is not None:
            self.inference_cache.clear()
        result = super().train(mode)
        # Official FastViTHD ConvFFN still has BN even in deployed/reparameterized mode.
        # Keep running statistics fixed when fine-tuning; affine weights remain trainable.
        for module in self.encoder.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        return result

    def _encode(self, images, metadata):
        b, v = images.shape[:2]
        encoded = self.encoder(images)
        patch = self.adapter(encoded["tokens"])
        aggregator = self.backend.aggregator
        prefix = [
            camera_roles(aggregator.camera_token, metadata["sequence_indices"]),
            camera_roles(aggregator.register_token, metadata["sequence_indices"]),
        ]
        if self.scene_tokens is not None:
            prefix.append(self.scene_tokens.expand(b, v, -1, -1))
        memory = None
        if self.memory is not None:
            memory, projected = self.memory(encoded["features"], b, v)
            prefix.append(projected)
        tokens = torch.cat([*prefix, patch], 2)
        if self.view_time_position is not None:
            coordinates = torch.stack(
                [metadata["time_ids"], metadata["camera_ids"]], -1
            ).float()
            tokens = tokens + self.view_time_position(
                fourier_coordinates(coordinates).to(tokens.dtype)
            ).unsqueeze(2)
        return dict(
            tokens=tokens,
            features=encoded["features"],
            memory=memory,
            grid_hw=encoded["grid_hw"],
        )

    def _cached_encode(self, images, metadata, identity, context):
        if self.training or torch.is_grad_enabled():
            raise ValueError("Cache is inference-only: use eval() and torch.no_grad()")
        if images.shape[0] != 1:
            raise ValueError(
                "Each cache instance owns exactly one scene stream (batch=1)"
            )
        for key in ("scene_id", "reference_id", "preprocessing_id", "content_keys"):
            if key not in identity:
                raise ValueError(f"Cache identity requires {key}")
        if len(identity["content_keys"]) != images.shape[1]:
            raise ValueError("One immutable content key is required per input view")
        if any(
            not isinstance(identity[key], str) or not identity[key]
            for key in ("scene_id", "reference_id", "preprocessing_id")
        ):
            raise ValueError(
                "Scene/reference/preprocessing cache identities must be nonempty strings"
            )
        if any(not isinstance(key, str) or not key for key in identity["content_keys"]):
            raise ValueError("Content keys must be immutable, nonempty strings")
        cache = self.inference_cache
        signature = (
            identity["scene_id"],
            identity["reference_id"],
            identity["preprocessing_id"],
            tuple(images.shape[-3:]),
            str(images.device),
            str(images.dtype),
            torch.is_autocast_enabled(images.device.type),
            str(torch.get_autocast_dtype(images.device.type)),
            json.dumps(self.extension_config, sort_keys=True),
            tuple((id(p), p._version) for p in self.parameters()),
            tuple((id(p), p._version) for p in self.buffers()),
            None if context is None else (context.plan.ranks, context.plan.layout),
        )
        cache.bind(signature)
        # Camera-SP prefix needs cross-rank attention: cache only pre-attention features.
        prefix_layers = (
            self.fvtr.get("front_layers", 4)
            if self.fvtr.get("enabled", False)
            and (
                context is None
                or context.plan.size == 1
                or context.plan.layout.axis == "time"
            )
            else 0
        )
        pieces = []
        for time in metadata["time_ids"][0].unique(sorted=True).tolist():
            index = (metadata["time_ids"][0] == time).nonzero().flatten()
            subset = {k: v.index_select(1, index) for k, v in metadata.items()}
            key = (
                time,
                tuple(identity["content_keys"][i] for i in index.tolist()),
                tuple(subset["camera_ids"][0].tolist()),
                tuple(subset["sequence_indices"][0].tolist()),
            )
            entry = cache.get(key)
            if entry is None:
                entry = self._encode(images.index_select(1, index), subset)
                if prefix_layers:
                    entry["tokens"], _ = run_aggregator(
                        self.backend.aggregator,
                        entry["tokens"],
                        entry["grid_hw"],
                        self.prefix,
                        subset,
                        fvtr=self.fvtr,
                        scene_count=self.scene_count,
                        stop=prefix_layers,
                    )
                cache.put(key, entry)
            pieces.append(entry)
        encoded = dict(
            tokens=torch.cat([p["tokens"] for p in pieces], 1),
            features={
                k: torch.cat([p["features"][k] for p in pieces], 0)
                for k in pieces[0]["features"]
            },
            memory=torch.cat([p["memory"] for p in pieces], 1) if self.memory else None,
            grid_hw=pieces[0]["grid_hw"],
        )
        return encoded, prefix_layers

    def forward(self, images, metadata=None, parallel=None, cache_identity=None):
        metadata = metadata_for(images, metadata, parallel)
        if cache_identity is not None:
            if self.inference_cache is None:
                raise ValueError("Inference cache is disabled")
            encoded, start = self._cached_encode(
                images, metadata, cache_identity, parallel
            )
        else:
            encoded, start = self._encode(images, metadata), 0
        _, features = run_aggregator(
            self.backend.aggregator,
            encoded["tokens"],
            encoded["grid_hw"],
            self.prefix,
            metadata,
            parallel,
            self.fvtr,
            self.scene_count,
            start=start,
        )
        output = geometry_heads(
            self.backend, features, self.prefix, encoded["grid_hw"], images, parallel
        )
        b, v, _, h, w = images.shape
        for source, target in (
            ("depth_coarse", "depth"),
            ("confidence_coarse", "confidence"),
        ):
            value = output[source]
            output[target] = F.interpolate(
                value.reshape(b * v, 1, *value.shape[-2:]),
                (h, w),
                mode="bilinear",
                align_corners=False,
            ).reshape(b, v, h, w)
        if self.refinement is not None:
            with torch.autocast(device_type=images.device.type, enabled=False):
                output["depth_unrefined"] = output["depth"]
                output["depth"] = self.refinement(
                    output["depth"],
                    {k: x.float() for k, x in encoded["features"].items()},
                    encoded["memory"].float(),
                )
        output["extrinsics"], output["intrinsics"] = encoding_to_camera(
            output["pose_enc"], (h, w)
        )
        output.update(
            grid_hw=encoded["grid_hw"],
            patch_tokens_per_view=encoded["grid_hw"][0] * encoded["grid_hw"][1],
        )
        if self.query_decoder is not None and self.training:
            output["memory_for_aux"] = encoded["memory"]
            output["memory_grid_hw"] = tuple(encoded["features"]["s2"].shape[-2:])
        if cache_identity is not None:
            output["cache_stats"] = self.inference_cache.stats()
        return output
