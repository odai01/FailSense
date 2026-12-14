#!/usr/bin/env python
"""Diagnostic-only cache: the existing 2,000 detector-VALIDATION image IDs,
corrupted with the 3 TRAINING-exposure corruption types (gaussian_blur,
saturate, spatter) at all 5 severities -- 30,000 samples, NO clean
component (the existing val cache already has the 2,000 clean images).

Purpose: disentangle "unseen corruption type" from "unseen images" as
confounds in FailSense's/ConfidNet's poor validation generalization. This
pool reuses the SAME validation image IDs as the existing detector_val
cache, but exposes them to corruption types the detector-training stage
DID see (unlike the existing val cache, which uses speckle_noise, a type
NONE of the detectors ever saw).

Pure frozen-model INFERENCE (Model A + both probes, no training, no
gradient computation) -- analogous to the original detector-cache
extraction, not a new kind of operation.

Writes to a NEW, separate cache file -- does NOT touch or overwrite
detector_val_cache.npz, detector_val_provenance.json, or the split files.
"""
from __future__ import annotations

import datetime
import json
import platform

import _bootstrap  # noqa: F401

import torch

from failsense import config, corruptions, detector_cache, splits
from failsense.detector_pool import build_pool_records
from failsense.model import load_model_a
from failsense.probes import load_checkpoint as load_probe_checkpoint

POOL_NAME = "diagnostic_seen_corruption_val"
TRAIN_EXPOSURE_CORRUPTIONS = corruptions.EXTRA_TRAIN_CORRUPTIONS  # (gaussian_blur, saturate, spatter)


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[build_diagnostic_cache] device = {device}")

    split = splits.load_split()
    print(f"[build_diagnostic_cache] Using the EXISTING detector-validation image IDs "
          f"(n={len(split.val_ids)}, seed={split.seed}) -- split definitions unchanged, read-only.")

    records = build_pool_records(
        split.val_ids, TRAIN_EXPOSURE_CORRUPTIONS, severities=(1, 2, 3, 4, 5), include_clean=False
    )
    print(f"[build_diagnostic_cache] Diagnostic pool size = {len(records)} (expected 30000: "
          f"3 corruptions x 5 severities x 2000 val IDs)")
    assert len(records) == 30_000, f"Expected 30,000 records, got {len(records)}"

    # ---- Scope guards: still using only existing val IDs, no test IDs, no standard corruptions ----
    test_id_set = set(split.test_ids.tolist())
    ids_used = {r.image_id for r in records}
    assert ids_used.issubset(set(split.val_ids.tolist())), "Diagnostic pool must use ONLY existing val IDs"
    assert ids_used.isdisjoint(test_id_set), "detector-test IDs leaked into the diagnostic pool!"
    corruptions_used = {r.corruption for r in records}
    assert corruptions_used == set(TRAIN_EXPOSURE_CORRUPTIONS)
    assert corruptions_used.isdisjoint(corruptions.STANDARD_CORRUPTIONS)
    print("[build_diagnostic_cache] Scope guards passed: val IDs only, no test IDs, no standard corruptions.")

    model = load_model_a(device=device)
    probe1 = load_probe_checkpoint("layer1", device=device)
    probe2 = load_probe_checkpoint("layer2", device=device)
    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert all(not p.requires_grad for p in probe1.parameters())
    assert all(not p.requires_grad for p in probe2.parameters())
    print("[build_diagnostic_cache] Model A + probe1 + probe2 loaded and confirmed frozen (inference only).")

    result = detector_cache.extract_detector_cache(model, probe1, probe2, device, records)
    print(f"[build_diagnostic_cache] Extracted {result.num_records} records in {result.wall_time_seconds:.2f}s")

    cache_path = detector_cache.save_detector_cache(result, POOL_NAME)
    print(f"[build_diagnostic_cache] Saved NEW cache to {cache_path} "
          f"(existing detector_val_cache.npz was NOT touched).")

    provenance = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "purpose": "Diagnostic only: existing val image IDs x training-exposure corruptions, to separate "
                   "'unseen images' from 'unseen corruption type' as causes of validation-set generalization loss.",
        "hardware": {"python_version": platform.python_version(), "torch_version": torch.__version__,
                     "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        "num_records": result.num_records,
        "extraction_wall_time_seconds": result.wall_time_seconds,
        "image_ids_source": "existing detector_val_ids (reports/splits/detector_split_ids.json), UNCHANGED",
        "corruptions_used": sorted(TRAIN_EXPOSURE_CORRUPTIONS),
        "severities_used": [1, 2, 3, 4, 5],
        "does_not_overwrite": ["detector_val_cache.npz", "detector_val_provenance.json", "detector_split_ids.json"],
    }
    detector_cache.save_provenance(POOL_NAME, provenance)
    print(f"[build_diagnostic_cache] Saved provenance alongside it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
