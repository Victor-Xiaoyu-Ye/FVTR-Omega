"""Explicit dataset routing; omitted dataset retains the historic DL3DV reader."""

from .dl3dv import DL3DVOnline


def create_dataset(*, split, dataset="dl3dv", **kwargs):
    if dataset == "dl3dv":
        return DL3DVOnline(split=split, **kwargs)
    if dataset == "mvs_synth":
        from .mvs_synth import MVSSynthOnline

        return MVSSynthOnline(split=split, **kwargs)
    if dataset == "scannetpp":
        from .scannetpp import ScanNetPPOnline

        return ScanNetPPOnline(split=split, **kwargs)
    raise ValueError(f"Unsupported dataset: {dataset!r}")
