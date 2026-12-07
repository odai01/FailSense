"""CIFAR-10 dataset/dataloader helpers, kept entirely inside FailSense/.runtime.

Only the deterministic, augmentation-free "eval" transform is defined here
(ToTensor + Normalize). This is intentional: Model A is frozen and this
stage only needs faithful, reproducible preprocessing for inference and
preprocessing verification -- not training-time augmentation.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR10

from . import config


def eval_transform(
    mean: Tuple[float, float, float] = config.CIFAR10_MEAN,
    std: Tuple[float, float, float] = config.CIFAR10_STD,
) -> transforms.Compose:
    """Deterministic ToTensor + Normalize pipeline, no augmentation."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def get_cifar10_dataset(train: bool, download: bool = True) -> CIFAR10:
    """Return the official CIFAR-10 train or test split, rooted under FailSense/.runtime/data."""
    return CIFAR10(
        root=str(config.DATA_DIR),
        train=train,
        download=download,
        transform=eval_transform(),
    )


def get_cifar10_loader(
    train: bool,
    batch_size: int,
    shuffle: bool = False,
    num_workers: int = 2,
    download: bool = True,
) -> DataLoader:
    dataset = get_cifar10_dataset(train=train, download=download)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def get_cifar10_test_subset_loader(
    image_ids: Sequence[int],
    batch_size: int = 500,
    num_workers: int = 0,
    download: bool = True,
) -> DataLoader:
    """CIFAR-10 TEST split restricted to a specific set of image IDs.

    Used to evaluate Model A on exactly one detector split (e.g. the
    validation IDs from :mod:`failsense.splits`) without touching any other
    test image. ``image_ids`` are indices into the canonical, unshuffled
    CIFAR-10 test set (the same indexing CIFAR-10-C's severity blocks use).
    """
    dataset = get_cifar10_dataset(train=False, download=download)
    subset = Subset(dataset, list(image_ids))
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
