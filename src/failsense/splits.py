"""Stratified splits over CIFAR-10 image IDs, plus leakage checks.

Two independent splits live here, over two disjoint populations -- never
conflate their ID spaces, they are indices into different datasets:

1. ``DetectorSplit`` -- over the 10,000 original CIFAR-10 TEST image IDs
   (0..9999). The same ID also indexes every CIFAR-10-C corrupted variant
   of that image (any corruption type, any severity), since CIFAR-10-C's
   per-severity blocks are stored in that same original index order.
   Fixing the split at the ID level and always indexing consistently is
   what guarantees zero leakage across corruption types/severities: see
   ``check_no_leakage`` and ``check_corruption_array_alignment``.

2. ``ProbeSplit`` -- over the 50,000 CIFAR-10 TRAINING image IDs
   (0..49999), used only for training/validating the intermediate-layer
   classification probes. Entirely separate from the detector split and
   from CIFAR-10-C.

Both use the same underlying per-class stratified shuffle-and-slice
routine (``_stratified_class_partition``), parameterized by fractions, so
the two call sites can't silently drift into different splitting logic.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from . import config

NUM_TEST_IMAGES = 10_000
TRAIN_FRACTION = 0.5
VAL_FRACTION = 0.2
TEST_FRACTION = 0.3
assert abs((TRAIN_FRACTION + VAL_FRACTION + TEST_FRACTION) - 1.0) < 1e-9

NUM_TRAIN_IMAGES = 50_000
PROBE_TRAIN_FRACTION = 0.9
PROBE_VAL_FRACTION = 0.1
assert abs((PROBE_TRAIN_FRACTION + PROBE_VAL_FRACTION) - 1.0) < 1e-9

SPLIT_FILE = config.REPORTS_DIR / "splits" / "detector_split_ids.json"
PROBE_SPLIT_FILE = config.REPORTS_DIR / "splits" / "probe_split_ids.json"


def _stratified_class_partition(labels: np.ndarray, fractions: Sequence[float], seed: int) -> List[np.ndarray]:
    """Shared core: for each class, shuffle its indices with a seeded RNG and
    slice proportionally according to ``fractions`` (which must sum to 1).
    Classes are processed in ascending label order using a single RNG
    instance seeded once, so the result is fully deterministic given
    ``seed``. Returns one sorted ID array per fraction, same order as given.
    """
    assert abs(sum(fractions) - 1.0) < 1e-9, f"fractions must sum to 1, got {fractions}"
    rng = np.random.default_rng(seed)
    parts: List[List[np.ndarray]] = [[] for _ in fractions]

    for cls in sorted(np.unique(labels).tolist()):
        cls_ids = np.nonzero(labels == cls)[0]
        rng.shuffle(cls_ids)
        n = len(cls_ids)
        cuts = np.cumsum([round(n * f) for f in fractions[:-1]])
        chunks = np.split(cls_ids, cuts)  # len(chunks) == len(fractions); last chunk absorbs any rounding remainder
        for i, chunk in enumerate(chunks):
            parts[i].append(chunk)

    return [np.sort(np.concatenate(p)) for p in parts]


@dataclass
class DetectorSplit:
    seed: int
    train_ids: np.ndarray  # image IDs (indices into the CIFAR-10 test set), ~50%
    val_ids: np.ndarray    # ~20%
    test_ids: np.ndarray   # ~30%

    def as_dict(self) -> Dict[str, object]:
        return {
            "seed": self.seed,
            "train_ids": self.train_ids.tolist(),
            "val_ids": self.val_ids.tolist(),
            "test_ids": self.test_ids.tolist(),
        }


def compute_stratified_split(labels: np.ndarray, seed: int = 42) -> DetectorSplit:
    """Stratified 50/20/30 split of the 10,000 CIFAR-10 TEST image IDs."""
    if labels.shape[0] != NUM_TEST_IMAGES:
        raise ValueError(f"Expected {NUM_TEST_IMAGES} labels, got {labels.shape[0]}")
    train_ids, val_ids, test_ids = _stratified_class_partition(
        labels, (TRAIN_FRACTION, VAL_FRACTION, TEST_FRACTION), seed
    )
    return DetectorSplit(seed=seed, train_ids=train_ids, val_ids=val_ids, test_ids=test_ids)


def save_split(split: DetectorSplit, path: Path = SPLIT_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split.as_dict(), indent=2))


def load_split(path: Path = SPLIT_FILE) -> DetectorSplit:
    data = json.loads(path.read_text())
    return DetectorSplit(
        seed=data["seed"],
        train_ids=np.array(data["train_ids"], dtype=np.int64),
        val_ids=np.array(data["val_ids"], dtype=np.int64),
        test_ids=np.array(data["test_ids"], dtype=np.int64),
    )


def check_no_leakage(split: DetectorSplit) -> Dict[str, object]:
    """Pairwise-disjointness + full-coverage checks over the ID split itself."""
    train, val, test = set(split.train_ids.tolist()), set(split.val_ids.tolist()), set(split.test_ids.tolist())
    union = train | val | test
    return {
        "train_val_disjoint": train.isdisjoint(val),
        "train_test_disjoint": train.isdisjoint(test),
        "val_test_disjoint": val.isdisjoint(test),
        "union_covers_all_ids": union == set(range(NUM_TEST_IMAGES)),
        "no_duplicates_within_any_split": (
            len(split.train_ids) == len(train)
            and len(split.val_ids) == len(val)
            and len(split.test_ids) == len(test)
        ),
        "sizes": {"train": len(train), "val": len(val), "test": len(test), "union": len(union)},
    }


@dataclass
class ProbeSplit:
    """Split over the 50,000 CIFAR-10 TRAINING image IDs (0..49999) -- a
    completely separate ID space from DetectorSplit. Used only for
    training/validating intermediate-layer classification probes.
    """

    seed: int
    train_ids: np.ndarray  # ~45,000
    val_ids: np.ndarray    # ~5,000

    def as_dict(self) -> Dict[str, object]:
        return {"seed": self.seed, "train_ids": self.train_ids.tolist(), "val_ids": self.val_ids.tolist()}


def compute_probe_split(labels: np.ndarray, seed: int = 42) -> ProbeSplit:
    """Stratified 90/10 (45,000 / 5,000) split of the CIFAR-10 TRAINING image IDs."""
    if labels.shape[0] != NUM_TRAIN_IMAGES:
        raise ValueError(f"Expected {NUM_TRAIN_IMAGES} labels, got {labels.shape[0]}")
    train_ids, val_ids = _stratified_class_partition(labels, (PROBE_TRAIN_FRACTION, PROBE_VAL_FRACTION), seed)
    return ProbeSplit(seed=seed, train_ids=train_ids, val_ids=val_ids)


def save_probe_split(split: ProbeSplit, path: Path = PROBE_SPLIT_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split.as_dict(), indent=2))


def load_probe_split(path: Path = PROBE_SPLIT_FILE) -> ProbeSplit:
    data = json.loads(path.read_text())
    return ProbeSplit(
        seed=data["seed"],
        train_ids=np.array(data["train_ids"], dtype=np.int64),
        val_ids=np.array(data["val_ids"], dtype=np.int64),
    )


def check_no_leakage_probe(split: ProbeSplit) -> Dict[str, object]:
    train, val = set(split.train_ids.tolist()), set(split.val_ids.tolist())
    union = train | val
    return {
        "train_val_disjoint": train.isdisjoint(val),
        "union_covers_all_ids": union == set(range(NUM_TRAIN_IMAGES)),
        "no_duplicates_within_any_split": len(split.train_ids) == len(train) and len(split.val_ids) == len(val),
        "sizes": {"train": len(train), "val": len(val), "union": len(union)},
    }


def check_corruption_array_alignment(
    corrupted_labels: np.ndarray, clean_labels: np.ndarray, num_severities: int = 5
) -> Dict[str, object]:
    """Verify a CIFAR-10-C ``*_labels``-aligned array's severity blocks line up
    with the clean CIFAR-10 test set's labels at every image ID, for every
    severity block. This is what makes "index by ID" safe across severities:
    if this check passes, the image at position ``i`` within every severity
    block is guaranteed to be the corrupted version of clean test image
    ``i``, so a single ID-level split can be reused unchanged across all
    severities/corruption types with no additional leakage risk.
    """
    expected_len = num_severities * NUM_TEST_IMAGES
    if corrupted_labels.shape[0] != expected_len:
        return {"shape_ok": False, "expected_len": expected_len, "actual_len": int(corrupted_labels.shape[0])}

    all_blocks_match = True
    per_severity = []
    for s in range(num_severities):
        block = corrupted_labels[s * NUM_TEST_IMAGES : (s + 1) * NUM_TEST_IMAGES]
        matches = bool(np.array_equal(block, clean_labels))
        per_severity.append({"severity": s + 1, "labels_match_clean_test_set": matches})
        all_blocks_match = all_blocks_match and matches

    return {"shape_ok": True, "all_severity_blocks_match_clean_labels": all_blocks_match, "per_severity": per_severity}
