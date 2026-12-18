#!/usr/bin/env python
"""Final held-out test, SEEN-corruption cache: the reserved 3,000
detector-TEST image IDs, corrupted with the 3 TRAINING-exposure
corruption types (gaussian_blur, saturate, spatter) at all 5 severities --
45,000 samples, NO clean component (build_final_test_cache.py already
covers clean). Mirrors diagnostic_seen_corruption_val's structure exactly,
just over the reserved test IDs instead of the val IDs.

Purpose: measure generalization to NEW (never-seen-before) images under
corruption types the detectors WERE trained on -- this is this project's
primary research question, and (per the approved final-test protocol) its
pooled AURC is the primary headline metric for the whole evaluation.

THIS TOUCHES THE RESERVED DETECTOR-TEST IDS. Run ONLY after
build_final_test_cache.py and the bootstrap preflight have both completed
and passed.

Pure frozen-model INFERENCE (Model A + both probes). Writes to a NEW cache
file; does not touch any existing cache or split file.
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

POOL_NAME = "diagnostic_seen_corruption_test"
SEEN_CORRUPTIONS = corruptions.EXTRA_TRAIN_CORRUPTIONS  # (gaussian_blur, saturate, spatter)


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[build_final_test_seen_corruption_cache] device = {device}")

    split = splits.load_split()
    print(f"[build_final_test_seen_corruption_cache] Using the EXISTING reserved detector-test image IDs "
          f"(n={len(split.test_ids)}, seed={split.seed}) -- split definitions unchanged, read-only.")

    records = build_pool_records(
        split.test_ids, SEEN_CORRUPTIONS, severities=(1, 2, 3, 4, 5), include_clean=False
    )
    expected = 3 * 5 * 3_000
    print(f"[build_final_test_seen_corruption_cache] Pool size = {len(records)} (expected {expected}: "
          f"3 corruptions x 5 severities x 3,000 test IDs)")
    assert len(records) == expected, f"Expected {expected} records, got {len(records)}"

    train_id_set = set(split.train_ids.tolist())
    val_id_set = set(split.val_ids.tolist())
    test_id_set = set(split.test_ids.tolist())
    ids_used = {r.image_id for r in records}
    assert ids_used == test_id_set
    assert ids_used.isdisjoint(train_id_set) and ids_used.isdisjoint(val_id_set)
    corruptions_used = {r.corruption for r in records}
    assert corruptions_used == set(SEEN_CORRUPTIONS)
    assert corruptions_used.isdisjoint(corruptions.STANDARD_CORRUPTIONS)
    assert "speckle_noise" not in corruptions_used
    print("[build_final_test_seen_corruption_cache] Scope guards passed: test IDs only, "
          "3 training-exposure corruptions only.")

    model = load_model_a(device=device)
    probe1 = load_probe_checkpoint("layer1", device=device)
    probe2 = load_probe_checkpoint("layer2", device=device)
    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert all(not p.requires_grad for p in probe1.parameters())
    assert all(not p.requires_grad for p in probe2.parameters())
    print("[build_final_test_seen_corruption_cache] Model A + probe1 + probe2 loaded and confirmed frozen.")

    result = detector_cache.extract_detector_cache(model, probe1, probe2, device, records)
    print(f"[build_final_test_seen_corruption_cache] Extracted {result.num_records} records "
          f"in {result.wall_time_seconds:.2f}s")

    cache_path = detector_cache.save_detector_cache(result, POOL_NAME)
    print(f"[build_final_test_seen_corruption_cache] Saved NEW cache to {cache_path}.")

    integrity = detector_cache.verify_cache_integrity(POOL_NAME, expected_num_records=expected, expected_image_id_max=9999)
    print(f"[build_final_test_seen_corruption_cache] Cache integrity checks: {json.dumps(integrity, indent=2)}")
    assert integrity["all_passed"]

    provenance = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "purpose": "FINAL HELD-OUT TEST, seen-corruption cache: reserved detector-test image IDs x the 3 "
                   "training-exposure corruption types. Primary headline evaluation (pooled AURC) is computed "
                   "on this cache.",
        "hardware": {"python_version": platform.python_version(), "torch_version": torch.__version__,
                     "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        "num_records": result.num_records,
        "extraction_wall_time_seconds": result.wall_time_seconds,
        "image_ids_source": "existing detector_test_ids (reports/splits/detector_split_ids.json), UNCHANGED",
        "corruptions_used": sorted(SEEN_CORRUPTIONS),
        "severities_used": [1, 2, 3, 4, 5],
        "cache_integrity_check": integrity,
        "does_not_overwrite": [
            "detector_train_cache.npz", "detector_val_cache.npz",
            "diagnostic_seen_corruption_val_cache.npz", "detector_test_cache.npz", "detector_split_ids.json",
        ],
    }
    detector_cache.save_provenance(POOL_NAME, provenance)
    print("[build_final_test_seen_corruption_cache] Saved provenance alongside it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
