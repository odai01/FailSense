"""Model A: a frozen, pretrained CIFAR-10 ResNet20 with intermediate-layer taps.

Loaded via ``torch.hub`` from a pinned revision of
``chenyaofo/pytorch-cifar-models`` (see :mod:`failsense.config`). The model
is always frozen (``requires_grad=False`` everywhere, eval mode) and kept in
FP32 -- no quantization, no AMP/half precision, by design.

This module intentionally does NOT define any auxiliary probes/classifiers
("Model B") -- it only exposes the frozen backbone's logits and a dict of
intermediate activations for future use.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Tuple

import torch
import torch.nn as nn

from . import config


@dataclass
class ModelAInfo:
    """Static metadata describing a loaded Model A instance."""

    hub_spec: str
    entrypoint: str
    num_classes: int
    num_parameters: int
    num_trainable_parameters: int
    dtype: str
    device: str
    layer_names: Tuple[str, ...]
    layer_output_shapes: Dict[str, Tuple[int, ...]] = field(default_factory=dict)


class ModelA(nn.Module):
    """Frozen-backbone wrapper around the pretrained CIFAR-10 ResNet20.

    ``forward`` returns ``(logits, activations)`` where ``activations`` is a
    dict mapping each name in ``layer_names`` to the corresponding
    intermediate tensor captured via forward hooks on this exact forward
    pass (hooks are registered once at construction time, not per call).
    """

    def __init__(self, backbone: nn.Module, layer_names: Iterable[str] = config.INTERMEDIATE_LAYERS):
        super().__init__()
        self.backbone = backbone
        self.layer_names = tuple(layer_names)
        self._activations: Dict[str, torch.Tensor] = {}
        self._handles = []
        self._register_hooks()

    # -- hook plumbing -----------------------------------------------------
    def _register_hooks(self) -> None:
        name_to_module = dict(self.backbone.named_modules())
        missing = [n for n in self.layer_names if n not in name_to_module]
        if missing:
            raise ValueError(
                f"Requested intermediate layer(s) not found on backbone: {missing}. "
                f"Available top-level modules: {list(dict(self.backbone.named_children()).keys())}"
            )
        for name in self.layer_names:
            module = name_to_module[name]
            handle = module.register_forward_hook(self._make_hook(name))
            self._handles.append(handle)

    def _make_hook(self, name: str):
        def _hook(_module, _inputs, output):
            self._activations[name] = output
        return _hook

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    # -- forward -------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        self._activations = {}
        logits = self.backbone(x)
        # Return a shallow copy so callers can't accidentally mutate the
        # internal buffer used by the next forward pass.
        return logits, dict(self._activations)

    # -- introspection ---------------------------------------------------
    @torch.no_grad()
    def describe(self, device: torch.device, input_size: int = config.INPUT_SIZE) -> ModelAInfo:
        """Run a single dummy forward pass to report architecture metadata."""
        dummy = torch.zeros(2, 3, input_size, input_size, dtype=torch.float32, device=device)
        _, activations = self.forward(dummy)
        shapes = {name: tuple(t.shape) for name, t in activations.items()}

        n_params = sum(p.numel() for p in self.backbone.parameters())
        n_trainable = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        any_param = next(self.backbone.parameters())

        return ModelAInfo(
            hub_spec=config.HUB_SPEC,
            entrypoint=config.MODEL_ENTRYPOINT,
            num_classes=config.NUM_CLASSES,
            num_parameters=n_params,
            num_trainable_parameters=n_trainable,
            dtype=str(any_param.dtype),
            device=str(device),
            layer_names=self.layer_names,
            layer_output_shapes=shapes,
        )


def freeze(module: nn.Module) -> nn.Module:
    """Freeze all parameters in place and force eval mode. Returns the module."""
    for p in module.parameters():
        p.requires_grad = False
    module.eval()
    return module


def load_model_a(
    device: torch.device | str = "cpu",
    *,
    layer_names: Iterable[str] = config.INTERMEDIATE_LAYERS,
    pretrained: bool = True,
) -> ModelA:
    """Load the frozen, FP32 Model A backbone from the pinned hub revision.

    Requires the hub repo + checkpoint to already be reachable, either from
    the network or (preferably, for reproducible/offline SLURM runs) from
    the local cache populated by ``scripts/download_assets.py``.
    """
    backbone = torch.hub.load(
        config.HUB_SPEC,
        config.MODEL_ENTRYPOINT,
        pretrained=pretrained,
        trust_repo=True,
    )
    # Force FP32 explicitly (the checkpoint already loads as FP32, but this
    # makes the "no quantization / no AMP" requirement an invariant rather
    # than an assumption).
    backbone = backbone.float()
    freeze(backbone)

    model = ModelA(backbone, layer_names=layer_names)
    model.to(device)
    freeze(model)  # re-assert after .to(): parameters are the same tensors, but be explicit
    return model
