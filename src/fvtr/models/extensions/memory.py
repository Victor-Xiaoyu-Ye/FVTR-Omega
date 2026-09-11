"""S2/S3 learned query memory with Fourier coordinates and gated depth refinement."""

import math
import torch
from torch import nn
import torch.nn.functional as F


def fourier_coordinates(coordinates, bands=8):
    frequencies = 2.0 ** torch.arange(
        bands, device=coordinates.device, dtype=torch.float32
    )
    phases = coordinates.float().unsqueeze(-1) * frequencies * math.pi
    return torch.cat(
        [coordinates.float(), phases.sin().flatten(-2), phases.cos().flatten(-2)], -1
    )


def uv_grid(h, w, device):
    y, x = torch.meshgrid(
        (torch.arange(h, device=device) + 0.5) / h,
        (torch.arange(w, device=device) + 0.5) / w,
        indexing="ij",
    )
    return torch.stack([x, y], -1).reshape(-1, 2)


class QueryBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.qnorm, self.knorm = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, queries, memory):
        normalized = self.knorm(memory)
        queries = (
            queries
            + self.attention(
                self.qnorm(queries), normalized, normalized, need_weights=False
            )[0]
        )
        return queries + self.ffn(queries)


class HighResMemory(nn.Module):
    def __init__(self, dim=256, counts=(32, 64), layers=2, heads=4, bands=8):
        super().__init__()
        if len(counts) != 2 or min(counts) < 1 or layers < 1 or dim % heads:
            raise ValueError("Invalid S2/S3 memory configuration")
        self.dim, self.counts, self.bands = dim, tuple(counts), bands
        self.projections = nn.ModuleDict(
            {"s2": nn.Conv2d(384, dim, 1), "s3": nn.Conv2d(768, dim, 1)}
        )
        self.queries = nn.ParameterList(
            [nn.Parameter(torch.randn(1, n, dim) * 0.02) for n in counts]
        )
        self.position = nn.Linear(2 + 4 * bands, dim)
        self.blocks = nn.ModuleList([QueryBlock(dim, heads) for _ in range(layers)])
        self.to_omega = nn.Linear(dim, 1024)
        self.gate = nn.Parameter(torch.tensor(0.01))

    def forward(self, features, batch, views):
        results = []
        for stage, queries in zip(("s2", "s3"), self.queries):
            x = self.projections[stage](features[stage])
            h, w = x.shape[-2:]
            x = x.flatten(2).transpose(1, 2)
            positions = self.position(
                fourier_coordinates(uv_grid(h, w, x.device), self.bands).to(x.dtype)
            )
            x = x + positions
            q = queries.expand(batch * views, -1, -1).to(x.dtype)
            for block in self.blocks:
                q = block(q, x)
            results.append(q.reshape(batch, views, q.shape[1], self.dim))
        memory = torch.cat(results, 2)
        return memory, self.to_omega(memory) * self.gate.tanh()


class HighResRefinement(nn.Module):
    """Keep Omega DPT intact; decode a gated full-resolution log-depth residual."""

    def __init__(self, memory_dim=256, channels=64, heads=4):
        super().__init__()
        self.s2 = nn.Conv2d(384, channels, 1)
        self.s3 = nn.Conv2d(768, channels, 1)
        self.memory_projection = nn.Linear(memory_dim, channels)
        self.read = QueryBlock(channels, heads)
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, 16, 3, padding=1),
            nn.PixelShuffle(4),
        )
        nn.init.zeros_(self.refine[2].weight)
        nn.init.zeros_(self.refine[2].bias)
        self.gate = nn.Parameter(torch.tensor(-4.0))

    def forward(self, depth, features, memory):
        b, v, h, w = depth.shape
        x = self.s2(features["s2"])
        x = x + F.interpolate(
            self.s3(features["s3"]),
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        height, width = x.shape[-2:]
        q = self.read(
            x.flatten(2).transpose(1, 2), self.memory_projection(memory.flatten(0, 1))
        )
        x = q.transpose(1, 2).reshape(b * v, -1, height, width)
        x = F.interpolate(
            x, size=(h // 4, w // 4), mode="bilinear", align_corners=False
        )
        delta = self.refine(x).reshape(b, v, h, w)
        return depth * torch.exp(self.gate.sigmoid() * delta.clamp(-5, 5))


class MemoryDepthQueries(nn.Module):
    def __init__(self, dim=256, heads=4, bands=8):
        super().__init__()
        self.bands = bands
        self.position = nn.Linear(4 + 8 * bands, dim)
        self.decoder = QueryBlock(dim, heads)
        self.output = nn.Linear(dim, 1)

    def forward(self, memory, uv, time_ids, camera_ids, chunk_size=1024):
        n, q, _ = uv.shape
        coordinates = torch.cat(
            [
                uv,
                time_ids[:, None, None].expand(n, q, 1).to(uv.dtype),
                camera_ids[:, None, None].expand(n, q, 1).to(uv.dtype),
            ],
            -1,
        )
        output = []
        for start in range(0, q, chunk_size):
            query = self.position(
                fourier_coordinates(
                    coordinates[:, start : start + chunk_size], self.bands
                ).to(memory.dtype)
            )
            output.append(self.output(self.decoder(query, memory))[..., 0])
        return torch.cat(output, 1)


@torch.no_grad()
def sample_depth_queries(depth, valid, grid_hw, queries=128, hard_ratio=0.7):
    """Training-only GT edge sampling. Padded queries have zero loss weight."""
    if queries < 1 or not 0 <= hard_ratio <= 1:
        raise ValueError("Invalid query sampling policy")
    b, v, h, w = depth.shape
    gh, gw = grid_hw
    mask = valid & torch.isfinite(depth) & (depth > 0)
    weight = F.interpolate(mask.float().reshape(b * v, 1, h, w), (gh, gw), mode="area")[
        :, 0
    ]
    total = F.interpolate(
        torch.where(mask, depth, 0).reshape(b * v, 1, h, w), (gh, gw), mode="area"
    )[:, 0]
    values = total / weight.clamp_min(1e-6)
    keep = (weight > 0) & torch.isfinite(values) & (values > 0)
    log = values.clamp_min(1e-6).log()
    score = torch.zeros_like(log)
    for axis in (-1, -2):
        first = [slice(None)] * 3
        second = [slice(None)] * 3
        first[axis], second[axis] = slice(None, -1), slice(1, None)
        first, second = tuple(first), tuple(second)
        diff = torch.where(
            keep[first] & keep[second], (log[first] - log[second]).abs(), 0
        )
        score[first] = torch.maximum(score[first], diff)
        score[second] = torch.maximum(score[second], diff)
    indices, selected_valid = [], []
    for scores, available in zip(score.flatten(1).cpu(), keep.flatten(1).cpu()):
        candidates = available.nonzero().flatten()
        hard = candidates[
            torch.argsort(scores[candidates], descending=True, stable=True)
        ][: round(queries * hard_ratio)]
        chosen = hard.tolist()
        used = set(chosen)
        easy = candidates[torch.argsort(scores[candidates], stable=True)].tolist()
        chosen += [i for i in easy if i not in used][: max(0, queries - len(chosen))]
        chosen = chosen[:queries]
        selected_valid.append([True] * len(chosen) + [False] * (queries - len(chosen)))
        indices.append(chosen + [chosen[-1] if chosen else 0] * (queries - len(chosen)))
    idx = torch.tensor(indices, device=depth.device)
    selected = torch.tensor(selected_valid, device=depth.device)
    mean = torch.where(keep, values, 0).sum((-2, -1)) / keep.sum((-2, -1)).clamp_min(1)
    target = (
        (values.flatten(1).gather(1, idx) / mean[:, None].clamp_min(1e-6))
        .clamp_min(1e-6)
        .log()
    )
    uv = uv_grid(gh, gw, depth.device)[idx]
    return dict(uv=uv, target=target, valid=selected, indices=idx)
