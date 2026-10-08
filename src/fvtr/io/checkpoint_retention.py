"""Opt-in local checkpoint retention; remote objects are never removed."""

import json
from pathlib import Path, PurePosixPath


ALIASES = ("latest", "best", "final", "best_depth", "best_pose")


def checkpoint_path(name):
    path = PurePosixPath(name)
    if (
        len(path.parts) != 2
        or path.parts[0] != "checkpoints"
        or path.suffix != ".pt"
        or "\\" in name
        or ":" in name
        or ".." in path.parts
    ):
        raise ValueError("Invalid checkpoint object path")
    return name


class CheckpointRetention:
    def __init__(self, source, keep_last, write_json):
        if type(keep_last) is not int or keep_last < 1:
            raise ValueError("local_keep_last must be a positive integer")
        self.source, self.keep_last = Path(source), keep_last
        self.write_json = write_json
        self.path = self.source / "checkpoint_inventory.json"
        self.entries = {}
        if self.path.exists():
            inventory = json.loads(self.path.read_text(encoding="utf-8"))
            if inventory.get("schema") != "fvtr-checkpoint-inventory-v1":
                raise ValueError("Unsupported checkpoint retention inventory")
            self.entries = inventory["entries"]
            for name, entry in self.entries.items():
                if checkpoint_path(name) != entry["pointer"]["path"]:
                    raise ValueError("Checkpoint inventory identity differs")
                for reference in entry["references"]:
                    checkpoint_path(reference)

    def _write(self):
        self.write_json(
            self.path,
            dict(schema="fvtr-checkpoint-inventory-v1", entries=self.entries),
        )

    def register(self, pointer, state):
        name = checkpoint_path(pointer["path"])
        references = []
        for selected in state.get("selection_checkpoints", {}).values():
            if selected is not None and not selected.get("current_checkpoint"):
                references.append(checkpoint_path(selected["path"]))
        self.entries[name] = dict(pointer=pointer, references=references)
        self._write()

    def prune(self, verified, destinations):
        """Caller holds writer lock and has verified both publication receipts."""
        if len(set(destinations)) != 2:
            raise ValueError("Local retention requires exactly two destinations")
        retained = set()
        for alias in ALIASES:
            pointer = self.source / (alias + ".json")
            if pointer.exists():
                retained.add(
                    checkpoint_path(
                        json.loads(pointer.read_text(encoding="utf-8"))["path"]
                    )
                )
        available = sorted(
            (
                (entry["pointer"]["step"], name)
                for name, entry in self.entries.items()
                if (self.source / name).is_file()
            ),
            reverse=True,
        )
        retained.update(name for _, name in available[: self.keep_last])
        for name in list(retained):
            for reference in self.entries.get(name, {}).get("references", []):
                retained.add(reference)
        removed = []
        for _, name in available:
            if name in retained:
                continue
            pointer = self.entries[name]["pointer"]
            if not all(
                verified.get(dest, {}).get(name) == pointer["sha256"]
                for dest in destinations
            ):
                continue
            path = self.source / name
            # Resolve before deleting, including any symlink in the local path.
            checkpoint_root = (self.source / "checkpoints").resolve()
            if not checkpoint_root.is_relative_to(
                self.source.resolve()
            ) or not path.resolve().is_relative_to(checkpoint_root):
                raise ValueError("Checkpoint retention path escaped its directory")
            path.unlink()
            removed.append(name)
        return removed
