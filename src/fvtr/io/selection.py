"""Restore selected checkpoints on cold resume, including their immutable objects."""

from pathlib import Path, PurePosixPath

from .artifacts import atomic_json, sha256, stage_checked
from .storage import join


def restore_selections(storage, output, roots, state, latest, *, prepared_latest=None):
    output = Path(output)
    selections = {}
    for alias, saved in state["selection_checkpoints"].items():
        if saved is None:
            selections[alias] = None
            continue
        pointer = latest if saved.get("current_checkpoint") else saved
        name = pointer["path"]
        if (
            alias not in ("best_depth", "best_pose")
            or PurePosixPath(name).is_absolute()
            or ".." in name.split("/")
            or "\\" in name
            or ":" in name
            or pointer["contract_sha256"] != state["contract_sha256"]
            or pointer["step"] > state["step"]
        ):
            raise ValueError("Invalid selection checkpoint in resume state")
        destination = output / name
        if not destination.exists() or sha256(destination) != pointer["sha256"]:
            # The current pointer's object is already verified in the resume cache.
            candidates = [join(root, name) for root in roots]
            if pointer == latest:
                candidates.insert(0, str(output / "resume/resume.pt"))
                if prepared_latest is not None:
                    candidates.insert(0, str(prepared_latest))
            stage_checked(storage, destination, candidates, pointer["sha256"])
        atomic_json(output / (alias + ".json"), pointer)
        if alias == "best_depth":
            atomic_json(output / "best.json", pointer)
        selections[alias] = pointer
    return selections
