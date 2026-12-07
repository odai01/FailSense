"""Reusable CIFAR-10-C loader.

CIFAR-10-C stores each corruption type as a single ``<name>.npy`` array of
shape (50000, 32, 32, 3), uint8 -- 5 severity blocks of 10,000 images each,
concatenated in severity order (1..5), with each block in the SAME image
order as the canonical CIFAR-10 test set. A single shared ``labels.npy``
(50000,) gives the matching labels (also 5 repeated blocks of the clean
test labels).

This loader lets callers select a corruption type, a subset of severities,
and/or a subset of the original 10,000 image IDs (e.g. a detector split
from :mod:`failsense.splits`), and always returns images normalized with
the same verified CIFAR-10 mean/std used for clean data, so Model A sees
distributionally consistent inputs regardless of source.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from . import config, corruptions
from .data import eval_transform

NUM_TEST_IMAGES = 10_000
SEVERITIES = (1, 2, 3, 4, 5)


def load_corruption_arrays(name: str, root: Path = config.CIFAR10C_DIR) -> Tuple[np.ndarray, np.ndarray]:
    """Load the raw (images, labels) arrays for one corruption type. No filtering."""
    images = np.load(root / f"{name}.npy")
    labels = np.load(root / "labels.npy")
    return images, labels


class CIFAR10CDataset(Dataset):
    """A filtered, normalized view over one CIFAR-10-C corruption type.

    Parameters
    ----------
    corruption: corruption type name (e.g. "gaussian_noise").
    severities: which severity levels (1-5) to include. Defaults to all 5.
    image_ids: which original CIFAR-10 test image IDs (0-9999) to include.
        Defaults to all 10,000. Use this with a :mod:`failsense.splits`
        split to restrict a corruption to, e.g., only the detector
        validation IDs.
    """

    def __init__(
        self,
        corruption: str,
        severities: Iterable[int] = SEVERITIES,
        image_ids: Optional[Sequence[int]] = None,
        root: Path = config.CIFAR10C_DIR,
    ):
        if corruption not in set(corruptions.ALL_CORRUPTIONS):
            raise ValueError(f"Unknown corruption type: {corruption!r}")
        self.corruption = corruption
        self.severities = tuple(severities)
        for s in self.severities:
            if s not in SEVERITIES:
                raise ValueError(f"Severity must be in {SEVERITIES}, got {s}")

        images, labels = load_corruption_arrays(corruption, root=root)
        if image_ids is None:
            image_ids = np.arange(NUM_TEST_IMAGES)
        image_ids = np.asarray(image_ids, dtype=np.int64)

        # Build the flat index list: for each requested severity, offset the
        # requested image IDs into that severity's block.
        flat_indices = []
        flat_severity = []
        flat_image_id = []
        for s in self.severities:
            offset = (s - 1) * NUM_TEST_IMAGES
            flat_indices.append(offset + image_ids)
            flat_severity.append(np.full(len(image_ids), s, dtype=np.int64))
            flat_image_id.append(image_ids)
        self._flat_indices = np.concatenate(flat_indices)
        self._severity_of = np.concatenate(flat_severity)
        self._image_id_of = np.concatenate(flat_image_id)

        self._images = images  # kept as uint8 HWC; converted per-item below
        self._labels = labels
        self._transform = eval_transform()

    def __len__(self) -> int:
        return len(self._flat_indices)

    def __getitem__(self, idx: int):
        flat_idx = self._flat_indices[idx]
        image = self._images[flat_idx]  # (32, 32, 3) uint8
        label = int(self._labels[flat_idx])
        tensor = self._transform(image)  # ToTensor + Normalize, same as clean data
        meta = {
            "image_id": int(self._image_id_of[idx]),
            "severity": int(self._severity_of[idx]),
            "corruption": self.corruption,
        }
        return tensor, label, meta
