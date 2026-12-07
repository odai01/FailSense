"""Global-average-pooled intermediate-layer feature extraction, with on-disk caching.

Features are extracted once from the frozen Model A and cached to
``.runtime/features/<split_name>_features.npz`` so later steps (probe
training, future Model B / ConfidNet-style experiments) never need to
re-run the backbone to get the same features again.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from . import config
from .data import get_cifar10_dataset
from .model import ModelA

FEATURE_CACHE_DIR: Path = config.RUNTIME_DIR / "features"


def global_average_pool(activation: torch.Tensor) -> torch.Tensor:
    """(N, C, H, W) -> (N, C) via adaptive average pooling to a single 1x1 cell.

    Equivalent to ``activation.mean(dim=(2, 3))``; uses adaptive_avg_pool2d
    so it also works unchanged on already-1x1 activations (e.g. the
    backbone's own ``avgpool`` output).
    """
    return F.adaptive_avg_pool2d(activation, output_size=1).flatten(1)


@dataclass
class ExtractionResult:
    features: Dict[str, np.ndarray]  # layer_name -> (N, C) float32, GAP'd
    labels: np.ndarray                # (N,) int64
    image_ids: np.ndarray             # (N,) int64 -- indices into the source CIFAR-10 split, in output order
    wall_time_seconds: float          # -1.0 if loaded from cache (unknown)
    num_images: int


@torch.no_grad()
def extract_features(
    model: ModelA,
    device: torch.device,
    image_ids: Sequence[int],
    layer_names: Iterable[str],
    train_split: bool,
    batch_size: int = 500,
) -> ExtractionResult:
    """Run the frozen backbone once over ``image_ids`` and return GAP'd
    features for each requested (already-hooked) layer, plus labels and
    the exact image IDs in output order (== input order of ``image_ids``).
    """
    dataset = get_cifar10_dataset(train=train_split, download=False)
    ids = np.asarray(image_ids, dtype=np.int64)
    subset = Subset(dataset, ids.tolist())
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)

    layer_names = tuple(layer_names)
    feats: Dict[str, list] = {name: [] for name in layer_names}
    labels_out = []

    start = time.time()
    for images, labels in loader:
        images = images.to(device=device, dtype=torch.float32)
        _, activations = model(images)
        for name in layer_names:
            pooled = global_average_pool(activations[name]).cpu().numpy().astype(np.float32)
            feats[name].append(pooled)
        labels_out.append(labels.numpy())
    elapsed = time.time() - start

    features = {name: np.concatenate(arrs, axis=0) for name, arrs in feats.items()}
    labels_arr = np.concatenate(labels_out, axis=0).astype(np.int64)
    return ExtractionResult(
        features=features,
        labels=labels_arr,
        image_ids=ids,
        wall_time_seconds=elapsed,
        num_images=len(ids),
    )


def cache_path(split_name: str) -> Path:
    FEATURE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return FEATURE_CACHE_DIR / f"{split_name}_features.npz"


def extraction_cache_exists(split_name: str) -> bool:
    return cache_path(split_name).exists()


def save_extraction(result: ExtractionResult, split_name: str) -> Path:
    path = cache_path(split_name)
    np.savez(
        path,
        labels=result.labels,
        image_ids=result.image_ids,
        **{f"feat_{name}": arr for name, arr in result.features.items()},
    )
    return path


def load_extraction(split_name: str, layer_names: Iterable[str]) -> ExtractionResult:
    path = cache_path(split_name)
    data = np.load(path)
    features = {name: data[f"feat_{name}"] for name in layer_names}
    return ExtractionResult(
        features=features,
        labels=data["labels"],
        image_ids=data["image_ids"],
        wall_time_seconds=-1.0,
        num_images=len(data["labels"]),
    )
