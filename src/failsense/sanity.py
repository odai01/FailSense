"""Reusable sanity/verification checks for Model A.

Two distinct checks, both reusable from a script or notebook:

1. ``run_training_batch_sanity`` -- a small, cheap forward-pass sanity test
   on a handful of CIFAR-10 *training* samples: output shape/dtype, no
   NaN/Inf, frozen-parameter invariants, and determinism of repeated
   forward passes (catches silently-unfrozen BatchNorm running stats).

2. ``verify_preprocessing_on_test_set`` -- a full-test-set (10,000 image)
   top-1 accuracy measurement, compared against the accuracy the pinned
   upstream repo reports for this checkpoint. This is how the assumed
   CIFAR-10 normalization constants in ``config.py`` (undocumented by the
   upstream repo itself) are actually verified, rather than merely assumed.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Dict, List

import torch

from . import config
from .data import get_cifar10_loader
from .model import ModelA


@dataclass
class TrainingBatchSanityResult:
    batch_size: int
    logits_shape: List[int]
    logits_dtype: str
    any_nan: bool
    any_inf: bool
    all_params_frozen: bool
    model_in_eval_mode: bool
    deterministic_repeat: bool  # two forward passes on the same batch give bit-identical logits
    sample_predictions: List[int]
    sample_true_labels: List[int]
    sample_batch_accuracy: float


@torch.no_grad()
def run_training_batch_sanity(
    model: ModelA, device: torch.device, batch_size: int = 32, num_workers: int = 0
) -> TrainingBatchSanityResult:
    loader = get_cifar10_loader(
        train=True, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    images, labels = next(iter(loader))
    images = images.to(device=device, dtype=torch.float32)
    labels = labels.to(device)

    logits_1, _ = model(images)
    logits_2, _ = model(images)  # repeat: must be identical since model is frozen + eval

    preds = logits_1.argmax(dim=1)
    acc = (preds == labels).float().mean().item()

    all_frozen = all(not p.requires_grad for p in model.backbone.parameters())

    return TrainingBatchSanityResult(
        batch_size=images.shape[0],
        logits_shape=list(logits_1.shape),
        logits_dtype=str(logits_1.dtype),
        any_nan=bool(torch.isnan(logits_1).any().item()),
        any_inf=bool(torch.isinf(logits_1).any().item()),
        all_params_frozen=all_frozen,
        model_in_eval_mode=not model.backbone.training,
        deterministic_repeat=bool(torch.equal(logits_1, logits_2)),
        sample_predictions=preds[:16].cpu().tolist(),
        sample_true_labels=labels[:16].cpu().tolist(),
        sample_batch_accuracy=acc,
    )


@dataclass
class PreprocessingVerificationResult:
    num_test_images: int
    measured_top1_accuracy: float
    reported_top1_accuracy: float
    abs_difference: float
    tolerance: float
    passed: bool
    wall_time_seconds: float


@torch.no_grad()
def verify_preprocessing_on_test_set(
    model: ModelA,
    device: torch.device,
    batch_size: int = 500,
    num_workers: int = 0,
    tolerance: float = 1.0,
) -> PreprocessingVerificationResult:
    """Measure top-1 accuracy on the full CIFAR-10 test set (10,000 images).

    Compared against ``config.REPORTED_TOP1_ACCURACY``. A close match is
    the empirical confirmation that the (otherwise undocumented upstream)
    normalization constants in ``config.py`` are correct; a large gap would
    indicate the wrong mean/std (or a loading problem) and must be
    investigated before any further FailSense component depends on them.
    """
    loader = get_cifar10_loader(
        train=False, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    start = time.time()
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device=device, dtype=torch.float32)
        labels = labels.to(device)
        logits, _ = model(images)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.shape[0]
    elapsed = time.time() - start

    measured = 100.0 * correct / total
    diff = abs(measured - config.REPORTED_TOP1_ACCURACY)

    return PreprocessingVerificationResult(
        num_test_images=total,
        measured_top1_accuracy=measured,
        reported_top1_accuracy=config.REPORTED_TOP1_ACCURACY,
        abs_difference=diff,
        tolerance=tolerance,
        passed=diff <= tolerance,
        wall_time_seconds=elapsed,
    )


def results_to_dict(*results) -> Dict:
    out = {}
    for r in results:
        out[type(r).__name__] = asdict(r)
    return out
