"""Forward-only boundary evidence for the SP gate; no production-model hooks."""

import torch

from sp_gate_compare import tensor_difference


def leaves(value, path=""):
    if torch.is_tensor(value):
        yield path, value
    elif isinstance(value, dict):
        for key, child in value.items():
            yield from leaves(child, f"{path}.{key}")
    elif isinstance(value, (tuple, list)):
        for i, child in enumerate(value):
            yield from leaves(child, f"{path}.{i}")


def local_reference(value, layout, views, parallel):
    if layout == "global":
        return value
    selection = parallel.frame_slice(views)
    if layout == "views":
        if value.shape[1] != views:
            raise ValueError("Trace view axis differs from the trusted window")
        return value[:, selection]
    if layout == "frames":
        if value.shape[0] % views:
            raise ValueError("Trace flattened frames do not divide by scene length")
        return value.reshape(-1, views, *value.shape[1:])[:, selection].flatten(0, 1)
    if layout == "sequence":
        if value.shape[1] % views:
            raise ValueError("Trace token sequence does not divide by scene length")
        return value.reshape(value.shape[0], views, -1, value.shape[-1])[
            :, selection
        ].flatten(1, 2)
    raise ValueError(f"Unknown trace layout: {layout}")


class ForwardTrace:
    """Capture SP1 boundaries or compare SP2 against the same ordered frames.

    Hooks are removed before backward, so checkpoint recomputation is not logged
    as a new forward. Intermediate differences are diagnostic, not new acceptance
    thresholds; the existing output/loss/gradient/state comparisons decide pass.
    """

    def __init__(self, model, *, reference=None, parallel=None, views=4):
        self.model, self.reference, self.parallel = model, reference, parallel
        self.views = views
        self.values, self.rows, self.errors = {}, {}, []
        self.handles, self.seen = [], set()

    def record(self, name, value, layout):
        for suffix, tensor in leaves(value):
            key = name + suffix
            kind = layout
            if layout == "encoder":
                kind = "frames" if suffix.startswith(".features.") else "views"
            if self.reference is None:
                self.values[key] = tensor.detach().cpu().clone()
            else:
                expected = local_reference(
                    self.reference[key], kind, self.views, self.parallel
                )
                self.rows[key] = tensor_difference(tensor, expected)

    def hook(self, name, layout):
        def capture(module, inputs, output):
            if name in self.seen:
                return
            self.seen.add(name)
            try:
                self.record(name, output, layout)
            except Exception as exc:
                # Never strand another rank inside attention collectives because
                # an observational hook failed. Report after the full step.
                self.errors.append(f"{name}: {type(exc).__name__}: {exc}")

        return capture

    def __enter__(self):
        points = {
            "encoder": "encoder",
            "adapter": "views",
            "backend.hr_memory.encoder_attention": "frames",
            "backend.scene_tokens": "global",
            "backend.aggregator": "views",
            "backend.camera_head": "global",
            "backend.dense_head": "views",
        }
        for name, module in self.model.named_modules():
            layout = points.get(name)
            if (
                name.startswith("backend.aggregator.frame_blocks.")
                and name.rsplit(".", 1)[-1].isdigit()
            ):
                layout = "frames"
            if name.startswith(
                "backend.aggregator.inter_frame_blocks."
            ) and name.endswith((".norm1", ".ls2")):
                # SP executes local Q/MLP directly instead of Block.__call__.
                # These shared submodules run on both paths.
                layout = "sequence"
            if layout:
                self.handles.append(
                    module.register_forward_hook(self.hook(name, layout))
                )
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def report(self):
        missing = (
            sorted(set(self.reference or {}) - set(self.rows))
            if self.reference is not None
            else []
        )
        return dict(
            first_outside_tolerance=next(
                (k for k, v in self.rows.items() if not v["passed"]), None
            ),
            boundaries=self.rows,
            errors=self.errors,
            missing_boundaries=missing,
        )

    def require_capture(self):
        if self.errors or not self.values:
            raise RuntimeError(f"Incomplete SP1 forward capture: {self.errors}")
