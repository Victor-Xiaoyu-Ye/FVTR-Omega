"""Bounded inference-only LRU. No bidirectional temporal state is cached."""

from collections import OrderedDict
import torch


def tensor_bytes(value):
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(tensor_bytes(x) for x in value.values())
    if isinstance(value, (tuple, list)):
        return sum(tensor_bytes(x) for x in value)
    return 0


def detached(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {k: detached(v) for k, v in value.items()}
    return value


class InferenceCache:
    def __init__(self, max_entries=16, max_bytes=512 * 1024**2):
        if max_entries < 1 or max_bytes < 1:
            raise ValueError("Cache must be bounded by positive entry and byte limits")
        self.max_entries, self.max_bytes = max_entries, max_bytes
        self.entries = OrderedDict()
        self.bytes, self.hits, self.misses = 0, 0, 0
        self.signature = None

    def clear(self):
        self.entries.clear()
        self.bytes, self.hits, self.misses = 0, 0, 0
        self.signature = None

    def bind(self, signature):
        if self.signature != signature:
            self.clear()
            self.signature = signature

    def get(self, key):
        if key not in self.entries:
            self.misses += 1
            return None
        value = self.entries.pop(key)
        self.entries[key] = value
        self.hits += 1
        return value

    def put(self, key, value):
        size = tensor_bytes(value)
        if size > self.max_bytes:
            return
        if key in self.entries:
            self.bytes -= tensor_bytes(self.entries.pop(key))
        while self.entries and (
            len(self.entries) >= self.max_entries or self.bytes + size > self.max_bytes
        ):
            self.bytes -= tensor_bytes(self.entries.popitem(last=False)[1])
        self.entries[key] = detached(value)
        self.bytes += size

    def stats(self):
        return dict(
            hits=self.hits,
            misses=self.misses,
            entries=len(self.entries),
            bytes=self.bytes,
        )
