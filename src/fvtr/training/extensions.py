"""One opt-in integration point for experimental model/loss/data/SP behavior."""

import torch

from fvtr.data.scene_shards import SceneShards
from fvtr.parallel.layout import (
    SceneLayout,
    SceneBatches,
    SceneSample,
    plan_for_rank,
    select_size,
)
from fvtr.parallel.collectives import SceneGroups, average_gradients, synchronize_model
from fvtr.models.extensions.memory import sample_depth_queries
from fvtr.losses import reconstruction_loss


class ExtensionTask:
    def __init__(self, config, runtime):
        self.cfg, self.runtime = config, runtime
        self.extension = config["model"].get("extensions", {})
        self.enabled = self.extension.get("enabled", False)
        self.sp_config = config["runtime"].get("scene_parallel", {})
        self.sp_enabled = self.sp_config.get("enabled", False)
        if self.sp_enabled and not self.enabled:
            raise ValueError(
                "Enable model extensions explicitly before enabling Scene Parallel"
            )
        self.layout = SceneLayout(config["data"]["views"], 1, "time")
        self.allowed = tuple(
            s
            for s in self.sp_config.get("allowed_sizes", [1, 2, 4, 8])
            if s <= runtime.world
        )
        self.mode = self.sp_config.get("mode", "max")
        self.groups = (
            SceneGroups(runtime.world, self.allowed) if self.sp_enabled else None
        )

    def wrap_dataset(self, dataset):
        return SceneShards(dataset) if self.sp_enabled else dataset

    def read(self, operation):
        if not self.sp_enabled:
            return operation()
        value, error = None, None
        try:
            value = operation()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        errors = self.runtime.all_objects(error)
        if any(errors):
            raise RuntimeError(
                f"Scene batch read failed before attention collectives: {errors}"
            )
        return value

    def sampler(self, start, total, batch):
        return SceneBatches(
            start,
            total,
            batch,
            self.runtime.rank,
            self.runtime.world,
            self.layout,
            self.allowed,
            self.mode,
            self.cfg["train"]["seed"],
        )

    def context(self, batch):
        if not self.sp_enabled:
            return None
        sizes = batch["sp_size"].tolist()
        if len(set(sizes)) != 1:
            raise ValueError("A rank batch must use one SP size")
        plan = plan_for_rank(
            self.layout, self.runtime.world, self.runtime.rank, sizes[0]
        )
        context = self.groups.context(plan)
        context.verify_batch(batch)
        return context

    def eval_item(self, dataset, j):
        if not self.sp_enabled:
            return dataset[j * self.runtime.world + self.runtime.rank]
        size = select_size(
            self.layout,
            self.runtime.world,
            self.allowed,
            self.mode,
            self.cfg["train"]["seed"],
            0,
        )
        plan = plan_for_rank(self.layout, self.runtime.world, self.runtime.rank, size)
        index = j * (self.runtime.world // size) + self.runtime.rank // size
        return dataset[SceneSample(index, plan)]

    @staticmethod
    def metadata(batch):
        if "sequence_indices" in batch:
            return {
                key: batch[key]
                for key in ("sequence_indices", "time_ids", "camera_ids")
            }
        b, v = batch["images"].shape[:2]
        indices = torch.arange(v, device=batch["images"].device).expand(b, -1)
        return dict(
            sequence_indices=indices,
            time_ids=indices,
            camera_ids=torch.zeros_like(indices),
        )

    def forward(self, wrapped, batch, context):
        if self.enabled:
            return wrapped(
                batch["images"], metadata=self.metadata(batch), parallel=context
            )
        return wrapped(batch["images"])

    def loss(self, model, prediction, batch, context, step=0):
        loss, metrics, target = reconstruction_loss(
            prediction, batch, self.cfg["train"]["loss_weights"], context
        )
        aux = self.extension.get("memory_aux", {})
        if self.enabled and aux.get("enabled", False) and model.training:
            hard_ratio = aux.get("hard_ratio", 0.7)
            progress = min(
                1.0,
                max(
                    0.0,
                    step
                    / max(
                        1, aux.get("schedule_steps", self.cfg["train"].get("steps", 1))
                    ),
                ),
            )
            hard_ratio += (
                aux.get("hard_ratio_end", hard_ratio) - hard_ratio
            ) * progress
            sample = sample_depth_queries(
                target["depth"],
                target["valid"],
                prediction["memory_grid_hw"],
                aux.get("queries", 128),
                hard_ratio,
            )
            metadata = self.metadata(batch)
            with torch.autocast(device_type=batch["images"].device.type, enabled=False):
                estimate = model.query_decoder(
                    prediction["memory_for_aux"].flatten(0, 1).float(),
                    sample["uv"],
                    metadata["time_ids"].flatten(),
                    metadata["camera_ids"].flatten(),
                    aux.get("chunk_size", 1024),
                )
            b, v = batch["images"].shape[:2]
            num = (
                ((estimate - sample["target"]).abs() * sample["valid"])
                .reshape(b, v, -1)
                .sum((1, 2))
            )
            den = sample["valid"].reshape(b, v, -1).sum((1, 2))
            extra = (
                context.mean_loss(num, den)
                if context is not None
                else num / den.clamp_min(1)
            ).mean()
            loss = loss + aux.get("weight", 0.1) * extra
            metrics["memory_depth_query_l1"] = extra.detach()
            metrics["memory_query_hard_ratio"] = extra.new_tensor(hard_ratio)
            metrics["loss"] = loss.detach()
        # Full-world gradient average must yield equal weights per independent scene.
        return loss * (context.plan.size if context is not None else 1), metrics, target

    def synchronize_initial_model(self, model):
        if self.sp_enabled:
            synchronize_model(model)

    def synchronize_gradients(self, parameters):
        if self.sp_enabled:
            average_gradients(parameters)
