"""Audited optimizer groups; every trainable tensor belongs to exactly one group."""

import hashlib
import json

import torch


def build_optimizer(model, config):
    specifications = config.get("parameter_groups")
    if not specifications:
        parameters = [p for p in model.parameters() if p.requires_grad]
        if not parameters:
            raise ValueError("No trainable parameters")
        return torch.optim.AdamW(
            parameters, lr=config["learning_rate"], weight_decay=config["weight_decay"]
        ), None
    names = [g["name"] for g in specifications]
    if len(names) != len(set(names)) or any(not n.isidentifier() for n in names):
        raise ValueError("Optimizer group names must be unique identifiers")
    groups = [
        dict(name=g["name"], lr=g["learning_rate"], params=[]) for g in specifications
    ]
    report = [
        dict(name=g["name"], learning_rate=g["learning_rate"], tensors=[])
        for g in specifications
    ]
    frozen = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            frozen += parameter.numel()
            continue
        matches = [
            i
            for i, g in enumerate(specifications)
            if any(name.startswith(p) for p in g["prefixes"])
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Trainable tensor must match exactly one optimizer group: {name}"
            )
        i = matches[0]
        groups[i]["params"].append(parameter)
        report[i]["tensors"].append(
            dict(name=name, shape=list(parameter.shape), parameters=parameter.numel())
        )
    for spec, group, row in zip(specifications, groups, report):
        count = sum(p.numel() for p in group["params"])
        if not count or group["lr"] <= 0 or count != spec["expected_parameters"]:
            raise ValueError(
                f"Optimizer group parameter count/LR differs: {group['name']} ({count})"
            )
        row["parameters"] = count
    audit = dict(
        groups=report,
        trainable_parameters=sum(g["parameters"] for g in report),
        frozen_parameters=frozen,
    )
    audit["sha256"] = hashlib.sha256(
        json.dumps(audit, sort_keys=True).encode()
    ).hexdigest()
    return torch.optim.AdamW(groups, weight_decay=config["weight_decay"]), audit


def group_statistics(optimizer):
    """Pre-clipping L2 gradient norms and LR used by the upcoming update."""
    metrics = {}
    for group in optimizer.param_groups:
        name = group["name"]
        if any(p.grad is None for p in group["params"]):
            raise RuntimeError(f"Missing gradient in trainable group: {name}")
        norm = torch.linalg.vector_norm(
            torch.stack([p.grad.detach().float().norm() for p in group["params"]])
        )
        metrics["gradient_norm_" + name] = norm
        metrics["learning_rate_" + name] = group["lr"]
    return metrics
