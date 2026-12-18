#!/usr/bin/env python
"""Final held-out test cache: the reserved 3,000 detector-TEST image IDs,
CLEAN plus the 15 STANDARD_CORRUPTIONS (reserved since the original
dataset-prep stage specifically for final testing, never used in any
detector training or validation step) at all 5 severities.

  clean:            3,000 (test IDs, uncorrupted)
  unseen-corruption: 225,000 (15 types x 5 severities x 3,000 test IDs)
  TOTAL:            228,000 records

Deliberately EXCLUDES speckle_noise (the 4th EXTRA corruption): it was
used as the detector-VALIDATION-time unseen-corruption proxy throughout
this project (detector_val cache, V2/V3 checkpoint selection via
corrupted-val AURC) -- i.e. it influenced which checkpoints were selected
-- so it must not be reused here as if it were a clean, never-touched
unseen-corruption type for the FINAL test.

THIS IS THE FIRST TIME THE RESERVED 3,000 DETECTOR-TEST IMAGE IDS ARE READ
BY ANYTHING IN THIS PROJECT. Run ONLY after the bootstrap preflight
verification (scripts/verify_bootstrap_preflight.py) has passed on
synthetic + existing validation data, and only once, as part of the single
approved final-test evaluation pass -- not for iterative exploration.

Pure frozen-model INFERENCE (Model A + both probes, no training, no
gradient computation), exactly like every prior detector-cache extraction.
Writes to a NEW cache file; does not touch detector_train_cache.npz,
detector_val_cache.npz, diagnostic_seen_corruption_val_cache.npz, or any
split file.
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

POOL_NAME = "detector_test"
UNSEEN_CORRUPTIONS = corruptions.STANDARD_CORRUPTIONS  # 15, reserved for final testing
EXCLUDED_CORRUPTION = "speckle_noise"  # detector-validation-time proxy; influenced V2/V3 checkpoint selection


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[build_final_test_cache] device = {device}")
    print("[build_final_test_cache] *** FIRST ACCESS OF THE RESERVED DETECTOR-TEST IMAGE IDS IN THIS PROJECT ***")

    split = splits.load_split()
    print(f"[build_final_test_cache] Using the EXISTING reserved detector-test image IDs "
          f"(n={len(split.test_ids)}, seed={split.seed}) -- split definitions unchanged, read-only.")

    assert EXCLUDED_CORRUPTION not in UNSEEN_CORRUPTIONS
    assert len(UNSEEN_CORRUPTIONS) == 15
    assert set(UNSEEN_CORRUPTIONS) == set(corruptions.STANDARD_CORRUPTIONS)

    records = build_pool_records(
        split.test_ids, UNSEEN_CORRUPTIONS, severities=(1, 2, 3, 4, 5), include_clean=True
    )
    expected = 3_000 + 15 * 5 * 3_000
    print(f"[build_final_test_cache] Pool size = {len(records)} (expected {expected}: "
          f"3,000 clean + 15 corruptions x 5 severities x 3,000 test IDs)")
    assert len(records) == expected, f"Expected {expected} records, got {len(records)}"

    # ---- Scope guards ----
    train_id_set = set(split.train_ids.tolist())
    val_id_set = set(split.val_ids.tolist())
    test_id_set = set(split.test_ids.tolist())
    ids_used = {r.image_id for r in records}
    assert ids_used == test_id_set, "Final test pool must use EXACTLY the reserved test IDs, nothing more/less"
    assert ids_used.isdisjoint(train_id_set) and ids_used.isdisjoint(val_id_set), (
        "Train/val IDs leaked into the final test pool!"
    )
    corruptions_used = {r.corruption for r in records if r.corruption != "clean"}
    assert corruptions_used == set(UNSEEN_CORRUPTIONS)
    assert EXCLUDED_CORRUPTION not in corruptions_used
    assert corruptions_used.isdisjoint(corruptions.EXTRA_TRAIN_CORRUPTIONS)
    print("[build_final_test_cache] Scope guards passed: test IDs only, 15 standard corruptions only, "
          "speckle_noise and training-exposure corruptions excluded.")

    model = load_model_a(device=device)
    probe1 = load_probe_checkpoint("layer1", device=device)
    probe2 = load_probe_checkpoint("layer2", device=device)
    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert all(not p.requires_grad for p in probe1.parameters())
    assert all(not p.requires_grad for p in probe2.parameters())
    print("[build_final_test_cache] Model A + probe1 + probe2 loaded and confirmed frozen (inference only).")

    result = detector_cache.extract_detector_cache(model, probe1, probe2, device, records)
    print(f"[build_final_test_cache] Extracted {result.num_records} records in {result.wall_time_seconds:.2f}s")

    cache_path = detector_cache.save_detector_cache(result, POOL_NAME)
    print(f"[build_final_test_cache] Saved NEW cache to {cache_path}.")

    integrity = detector_cache.verify_cache_integrity(POOL_NAME, expected_num_records=expected, expected_image_id_max=9999)
    print(f"[build_final_test_cache] Cache integrity checks: {json.dumps(integrity, indent=2)}")
    assert integrity["all_passed"]

    provenance = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "purpose": "FINAL HELD-OUT TEST cache: reserved detector-test image IDs x clean + 15 STANDARD_CORRUPTIONS "
                   "(reserved since original dataset-prep specifically for final testing). First-ever access of "
                   "the reserved test IDs in this project.",
        "hardware": {"python_version": platform.python_version(), "torch_version": torch.__version__,
                     "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        "num_records": result.num_records,
        "num_clean": 3_000,
        "num_unseen_corruption": 15 * 5 * 3_000,
        "extraction_wall_time_seconds": result.wall_time_seconds,
        "image_ids_source": "existing detector_test_ids (reports/splits/detector_split_ids.json), UNCHANGED",
        "unseen_corruptions_used": sorted(UNSEEN_CORRUPTIONS),
        "excluded_corruption": EXCLUDED_CORRUPTION,
        "excluded_corruption_reason": "Used as the detector-validation-time unseen-corruption proxy; influenced "
                                       "V2/V3 checkpoint selection via corrupted-val AURC -- not eligible as a "
                                       "clean, never-touched unseen type for the final test.",
        "severities_used": [1, 2, 3, 4, 5],
        "cache_integrity_check": integrity,
        "does_not_overwrite": [
            "detector_train_cache.npz", "detector_val_cache.npz",
            "diagnostic_seen_corruption_val_cache.npz", "detector_split_ids.json",
        ],
    }
    detector_cache.save_provenance(POOL_NAME, provenance)
    print("[build_final_test_cache] Saved provenance alongside it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
