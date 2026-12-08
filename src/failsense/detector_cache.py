"""Extract + cache everything the baseline detectors need, for one detector
pool (train or val): pooled layer1/2/3 features, final logits, both probes'
logits, ground-truth labels, failure labels, image IDs, corruption types,
and severities. Model A and both probes are frozen throughout -- this is a
pure forward-pass extraction, never a training step.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config, corruptions
from .detector_pool import DetectorPoolDataset, PoolRecord
from .features import global_average_pool
from .model import ModelA
from .probes import LinearProbe

DETECTOR_CACHE_DIR: Path = config.RUNTIME_DIR / "detector_cache"

# Fixed corruption-name <-> integer-code mapping so cached arrays can store a
# compact int8 code instead of variable-length strings; 0 is reserved for
# "clean". The mapping itself is saved in the provenance sidecar so it is
# never implicit.
_CORRUPTION_NAMES = (detector_pool_clean := "clean",) + tuple(corruptions.ALL_CORRUPTIONS)
CORRUPTION_TO_CODE: Dict[str, int] = {name: i for i, name in enumerate(_CORRUPTION_NAMES)}
CODE_TO_CORRUPTION: Dict[int, str] = {i: name for name, i in CORRUPTION_TO_CODE.items()}


@dataclass
class DetectorCacheResult:
    pooled_layer1: np.ndarray
    pooled_layer2: np.ndarray
    pooled_layer3: np.ndarray
    final_logits: np.ndarray
    probe1_logits: np.ndarray
    probe2_logits: np.ndarray
    labels: np.ndarray
    failure_labels: np.ndarray
    image_ids: np.ndarray
    corruption_codes: np.ndarray
    severities: np.ndarray
    wall_time_seconds: float
    num_records: int


@torch.no_grad()
def extract_detector_cache(
    model: ModelA,
    probe1: LinearProbe,
    probe2: LinearProbe,
    device: torch.device,
    records: List[PoolRecord],
    batch_size: int = 500,
    num_workers: int = 0,
) -> DetectorCacheResult:
    assert all(not p.requires_grad for p in model.backbone.parameters()), "Model A must be frozen"
    assert all(not p.requires_grad for p in probe1.parameters()), "probe1 must be frozen"
    assert all(not p.requires_grad for p in probe2.parameters()), "probe2 must be frozen"

    dataset = DetectorPoolDataset(records)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    out_layer1, out_layer2, out_layer3 = [], [], []
    out_final_logits, out_probe1_logits, out_probe2_logits = [], [], []
    out_labels, out_image_ids, out_corruption_codes, out_severities = [], [], [], []

    start = time.time()
    for images, labels, meta in loader:
        images = images.to(device=device, dtype=torch.float32)
        final_logits, activations = model(images)

        l1 = global_average_pool(activations["layer1"])
        l2 = global_average_pool(activations["layer2"])
        l3 = global_average_pool(activations["layer3"])
        p1_logits = probe1(l1)
        p2_logits = probe2(l2)

        out_layer1.append(l1.cpu().numpy().astype(np.float32))
        out_layer2.append(l2.cpu().numpy().astype(np.float32))
        out_layer3.append(l3.cpu().numpy().astype(np.float32))
        out_final_logits.append(final_logits.cpu().numpy().astype(np.float32))
        out_probe1_logits.append(p1_logits.cpu().numpy().astype(np.float32))
        out_probe2_logits.append(p2_logits.cpu().numpy().astype(np.float32))
        out_labels.append(labels.numpy().astype(np.int64))
        out_image_ids.append(np.asarray(meta["image_id"], dtype=np.int64))
        out_corruption_codes.append(np.array([CORRUPTION_TO_CODE[c] for c in meta["corruption"]], dtype=np.int8))
        out_severities.append(np.asarray(meta["severity"], dtype=np.int8))
    elapsed = time.time() - start

    labels_arr = np.concatenate(out_labels, axis=0)
    final_logits_arr = np.concatenate(out_final_logits, axis=0)
    preds = np.argmax(final_logits_arr, axis=1)
    failure_labels = (preds != labels_arr).astype(np.int64)

    return DetectorCacheResult(
        pooled_layer1=np.concatenate(out_layer1, axis=0),
        pooled_layer2=np.concatenate(out_layer2, axis=0),
        pooled_layer3=np.concatenate(out_layer3, axis=0),
        final_logits=final_logits_arr,
        probe1_logits=np.concatenate(out_probe1_logits, axis=0),
        probe2_logits=np.concatenate(out_probe2_logits, axis=0),
        labels=labels_arr,
        failure_labels=failure_labels,
        image_ids=np.concatenate(out_image_ids, axis=0),
        corruption_codes=np.concatenate(out_corruption_codes, axis=0),
        severities=np.concatenate(out_severities, axis=0),
        wall_time_seconds=elapsed,
        num_records=len(records),
    )


def cache_path(pool_name: str) -> Path:
    DETECTOR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return DETECTOR_CACHE_DIR / f"{pool_name}_cache.npz"


def provenance_path(pool_name: str) -> Path:
    DETECTOR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return DETECTOR_CACHE_DIR / f"{pool_name}_provenance.json"


def save_detector_cache(result: DetectorCacheResult, pool_name: str) -> Path:
    path = cache_path(pool_name)
    np.savez(
        path,
        pooled_layer1=result.pooled_layer1,
        pooled_layer2=result.pooled_layer2,
        pooled_layer3=result.pooled_layer3,
        final_logits=result.final_logits,
        probe1_logits=result.probe1_logits,
        probe2_logits=result.probe2_logits,
        labels=result.labels,
        failure_labels=result.failure_labels,
        image_ids=result.image_ids,
        corruption_codes=result.corruption_codes,
        severities=result.severities,
    )
    return path


def load_detector_cache(pool_name: str) -> DetectorCacheResult:
    data = np.load(cache_path(pool_name))
    return DetectorCacheResult(
        pooled_layer1=data["pooled_layer1"],
        pooled_layer2=data["pooled_layer2"],
        pooled_layer3=data["pooled_layer3"],
        final_logits=data["final_logits"],
        probe1_logits=data["probe1_logits"],
        probe2_logits=data["probe2_logits"],
        labels=data["labels"],
        failure_labels=data["failure_labels"],
        image_ids=data["image_ids"],
        corruption_codes=data["corruption_codes"],
        severities=data["severities"],
        wall_time_seconds=-1.0,
        num_records=len(data["labels"]),
    )


def save_provenance(pool_name: str, provenance: dict) -> Path:
    path = provenance_path(pool_name)
    path.write_text(json.dumps(provenance, indent=2))
    return path


def load_provenance(pool_name: str) -> dict:
    return json.loads(provenance_path(pool_name).read_text())


def verify_cache_integrity(pool_name: str, expected_num_records: int, expected_image_id_max: int) -> dict:
    """Re-derive what can be re-derived from a saved cache and check it
    still matches, rather than trusting the cache blindly:
      - every array has the expected length,
      - failure_labels == argmax(final_logits) != labels, recomputed fresh,
      - image_ids are all in [0, expected_image_id_max],
      - every corruption_code is a value CODE_TO_CORRUPTION actually knows.
    """
    result = load_detector_cache(pool_name)
    checks = {}

    arrays = {
        "pooled_layer1": result.pooled_layer1,
        "pooled_layer2": result.pooled_layer2,
        "pooled_layer3": result.pooled_layer3,
        "final_logits": result.final_logits,
        "probe1_logits": result.probe1_logits,
        "probe2_logits": result.probe2_logits,
        "labels": result.labels,
        "failure_labels": result.failure_labels,
        "image_ids": result.image_ids,
        "corruption_codes": result.corruption_codes,
        "severities": result.severities,
    }
    checks["all_arrays_expected_length"] = all(len(a) == expected_num_records for a in arrays.values())
    checks["num_records_matches_expected"] = result.num_records == expected_num_records

    recomputed_preds = np.argmax(result.final_logits, axis=1)
    recomputed_failure = (recomputed_preds != result.labels).astype(np.int64)
    checks["failure_labels_recomputation_matches_cache"] = bool(
        np.array_equal(recomputed_failure, result.failure_labels)
    )

    checks["image_ids_in_valid_range"] = bool(
        np.all(result.image_ids >= 0) and np.all(result.image_ids <= expected_image_id_max)
    )
    checks["all_corruption_codes_known"] = bool(set(np.unique(result.corruption_codes).tolist()).issubset(
        set(CODE_TO_CORRUPTION.keys())
    ))
    checks["severities_in_valid_range"] = bool(np.all((result.severities >= 0) & (result.severities <= 5)))
    checks["no_nan_or_inf_in_features_or_logits"] = bool(
        all(np.isfinite(a).all() for a in (
            result.pooled_layer1, result.pooled_layer2, result.pooled_layer3,
            result.final_logits, result.probe1_logits, result.probe2_logits,
        ))
    )

    checks["all_passed"] = all(v for k, v in checks.items() if k != "all_passed")
    return checks
