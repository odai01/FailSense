"""Unified clean+corrupted detector-pool dataset.

Builds the exact record lists described in the agreed plan:
  - detector-TRAIN pool: clean detector-train images + corrupted images
    from the 3 EXTRA_TRAIN_CORRUPTIONS x 5 severities, all indexed by the
    detector-train IDs only (80,000 = 5,000 + 3*5*5,000 records).
  - detector-VAL pool: clean detector-val images + corrupted images from
    the 1 EXTRA_VAL_CORRUPTION x 5 severities, indexed by the
    detector-val IDs only (12,000 = 2,000 + 1*5*2,000 records).

Each record is (image_id, corruption, severity) with corruption="clean"
and severity=0 for an uncorrupted image. A single Dataset serves both
clean and corrupted images transparently, applying the SAME verified
normalization either way.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from . import config, corruptions
from .data import eval_transform, get_cifar10_dataset

CLEAN = "clean"


@dataclass(frozen=True)
class PoolRecord:
    image_id: int
    corruption: str  # "clean" or a CIFAR-10-C corruption name
    severity: int    # 0 for clean, else 1-5


def build_pool_records(
    image_ids: Sequence[int],
    corruption_names: Sequence[str],
    severities: Sequence[int] = (1, 2, 3, 4, 5),
    include_clean: bool = True,
) -> List[PoolRecord]:
    """Deterministic record order: all clean records first (sorted by ID),
    then for each corruption (in the given order), for each severity (in
    the given order), all IDs (sorted). This fixed, documented order is
    what cached arrays are stored in.
    """
    image_ids = sorted(int(i) for i in image_ids)
    records: List[PoolRecord] = []
    if include_clean:
        records.extend(PoolRecord(image_id=i, corruption=CLEAN, severity=0) for i in image_ids)
    for name in corruption_names:
        for sev in severities:
            records.extend(PoolRecord(image_id=i, corruption=name, severity=sev) for i in image_ids)
    return records


class DetectorPoolDataset(Dataset):
    """Serves (tensor, label, record) for a list of PoolRecords.

    Clean images come from the canonical CIFAR-10 TEST set (``.data``,
    ``.targets``); corrupted images come from the corresponding
    CIFAR-10-C ``<name>.npy`` severity block, indexed by the SAME image
    ID -- the alignment already verified in ``scripts/build_splits.py``.
    """

    def __init__(self, records: Sequence[PoolRecord], root: "config.Path" = config.CIFAR10C_DIR):
        self.records = list(records)
        clean_ds = get_cifar10_dataset(train=False, download=False)
        self._clean_images: np.ndarray = clean_ds.data  # (10000, 32, 32, 3) uint8
        self._clean_labels: np.ndarray = np.array(clean_ds.targets, dtype=np.int64)

        needed_corruptions = {r.corruption for r in self.records if r.corruption != CLEAN}
        self._corruption_images: Dict[str, np.ndarray] = {}
        self._corruption_labels: Dict[str, np.ndarray] = {}
        for name in needed_corruptions:
            if name not in set(corruptions.ALL_CORRUPTIONS):
                raise ValueError(f"Unknown corruption type: {name!r}")
            self._corruption_images[name] = np.load(root / f"{name}.npy")
            self._corruption_labels[name] = np.load(root / "labels.npy")

        self._transform = eval_transform()

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, Dict[str, object]]:
        rec = self.records[idx]
        if rec.corruption == CLEAN:
            image = self._clean_images[rec.image_id]
            label = int(self._clean_labels[rec.image_id])
        else:
            flat_idx = (rec.severity - 1) * 10_000 + rec.image_id
            image = self._corruption_images[rec.corruption][flat_idx]
            label = int(self._corruption_labels[rec.corruption][flat_idx])
        tensor = self._transform(image)
        # A plain dict (not the PoolRecord dataclass) so torch's default
        # collate_fn can batch it (dicts/strs/ints are supported; an
        # arbitrary dataclass is not).
        meta = {"image_id": rec.image_id, "corruption": rec.corruption, "severity": rec.severity}
        return tensor, label, meta
