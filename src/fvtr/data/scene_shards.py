"""Shard before object reads; DataLoader workers never join process groups."""

import torch
from torch.utils.data import Dataset

from fvtr.parallel.layout import SceneSample


class SceneShards(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
        self.fingerprint = dataset.fingerprint

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, request: SceneSample):
        plan = request.plan
        if plan.layout.cameras != 1:
            raise ValueError(
                "DL3DV is temporal single-camera data; use a multi-camera adapter for camera-SP"
            )
        if self.dataset.views != plan.layout.frames:
            raise ValueError("Dataset and planned full scene length differ")
        item = self.dataset.get_sample(request.sample_index, plan.indices)
        item.update(
            sequence_indices=torch.tensor(plan.indices),
            time_ids=torch.tensor([i // plan.layout.cameras for i in plan.indices]),
            camera_ids=torch.tensor([i % plan.layout.cameras for i in plan.indices]),
            total_times=plan.layout.times,
            total_cameras=plan.layout.cameras,
            sp_size=plan.size,
            reference_owner=plan.reference_owner,
        )
        return item
