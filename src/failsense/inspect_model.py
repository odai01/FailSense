"""Reusable architecture-introspection helpers for Model A.

Separated from the CLI script (``scripts/inspect_model.py``) so the same
logic can be imported both standalone and from the sanity-check pipeline,
keeping the "identify intermediate layers and output dims" step modular and
reusable rather than duplicated.
"""
from __future__ import annotations

from typing import Any, Dict

import torch

from .model import ModelA, ModelAInfo


def module_tree(model: ModelA) -> str:
    """Human-readable module tree of the backbone (names, types, shapes)."""
    return repr(model.backbone)


def per_stage_param_counts(model: ModelA) -> Dict[str, int]:
    """Parameter count for each top-level named child of the backbone."""
    return {
        name: sum(p.numel() for p in child.parameters())
        for name, child in model.backbone.named_children()
    }


def architecture_summary(model: ModelA, device: torch.device) -> Dict[str, Any]:
    """Full architecture summary: metadata + per-layer output shapes + param counts."""
    info: ModelAInfo = model.describe(device=device)
    return {
        "hub_spec": info.hub_spec,
        "entrypoint": info.entrypoint,
        "num_classes": info.num_classes,
        "num_parameters": info.num_parameters,
        "num_parameters_millions": round(info.num_parameters / 1e6, 4),
        "num_trainable_parameters": info.num_trainable_parameters,
        "dtype": info.dtype,
        "device": info.device,
        "hooked_layer_names": list(info.layer_names),
        "hooked_layer_output_shapes": {k: list(v) for k, v in info.layer_output_shapes.items()},
        "per_top_level_module_param_counts": per_stage_param_counts(model),
    }
