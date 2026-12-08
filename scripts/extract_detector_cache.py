#!/usr/bin/env python
"""Extract + cache the detector-train (80,000) and detector-val (12,000)
pools: pooled layer1/2/3 features, final logits, both probes' logits,
labels, failure labels, image IDs, corruption types, severities.

Pools (fixed by the agreed plan, verified by assertion below, not assumed):
  - detector-train = clean(detector_train_ids) + EXTRA_TRAIN_CORRUPTIONS (3)
    x severities (5) x detector_train_ids  = 5,000 + 75,000 = 80,000
  - detector-val   = clean(detector_val_ids)   + EXTRA_VAL_CORRUPTION (1)
    x severities (5) x detector_val_ids      = 2,000 + 10,000 = 12,000

Model A and both probes stay frozen (forward passes only, under
torch.no_grad()). detector_test_ids and the 15 STANDARD_CORRUPTIONS are
never referenced anywhere in this script.
"""
from __future__ import annotations

import datetime
import json
import platform
import sys

import _bootstrap  # noqa: F401

import torch

from failsense import config, corruptions, detector_cache, splits
from failsense.detector_pool import build_pool_records
from failsense.model import load_model_a
from failsense.probes import load_checkpoint


def hardware_report(device: torch.device) -> dict:
    report = {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "device": str(device),
    }
    if torch.cuda.is_available():
        report["gpu_name"] = torch.cuda.get_device_name(device)
        report["cuda_version"] = torch.version.cuda
    return report


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[extract_detector_cache] device = {device}")

    split = splits.load_split()
    print(
        f"[extract_detector_cache] Loaded detector split (seed={split.seed}): "
        f"train={len(split.train_ids)}, val={len(split.val_ids)}, test={len(split.test_ids)} (test NOT used here)"
    )

    # ---- Hard scope guards: corruption assignment must match the agreed plan ----
    assert set(corruptions.EXTRA_TRAIN_CORRUPTIONS) == {"gaussian_blur", "saturate", "spatter"}
    assert corruptions.EXTRA_VAL_CORRUPTION == "speckle_noise"
    assert set(corruptions.EXTRA_TRAIN_CORRUPTIONS).isdisjoint(corruptions.STANDARD_CORRUPTIONS)
    assert corruptions.EXTRA_VAL_CORRUPTION not in corruptions.STANDARD_CORRUPTIONS
    assert corruptions.EXTRA_VAL_CORRUPTION not in corruptions.EXTRA_TRAIN_CORRUPTIONS

    train_records = build_pool_records(split.train_ids, corruptions.EXTRA_TRAIN_CORRUPTIONS)
    val_records = build_pool_records(split.val_ids, [corruptions.EXTRA_VAL_CORRUPTION])
    print(f"[extract_detector_cache] train pool size = {len(train_records)} (expected 80000)")
    print(f"[extract_detector_cache] val pool size   = {len(val_records)} (expected 12000)")
    assert len(train_records) == 80_000, f"Expected 80,000 train records, got {len(train_records)}"
    assert len(val_records) == 12_000, f"Expected 12,000 val records, got {len(val_records)}"

    # ---- Split-isolation guard: no record anywhere may reference a test ID ----
    test_id_set = set(split.test_ids.tolist())
    train_ids_used = {r.image_id for r in train_records}
    val_ids_used = {r.image_id for r in val_records}
    assert train_ids_used.isdisjoint(test_id_set), "detector-test IDs leaked into the train pool!"
    assert val_ids_used.isdisjoint(test_id_set), "detector-test IDs leaked into the val pool!"
    assert train_ids_used.issubset(set(split.train_ids.tolist()))
    assert val_ids_used.issubset(set(split.val_ids.tolist()))

    # ---- Corruption-isolation guard: no STANDARD_CORRUPTIONS anywhere ----
    train_corruptions_used = {r.corruption for r in train_records}
    val_corruptions_used = {r.corruption for r in val_records}
    assert train_corruptions_used.isdisjoint(corruptions.STANDARD_CORRUPTIONS)
    assert val_corruptions_used.isdisjoint(corruptions.STANDARD_CORRUPTIONS)
    print("[extract_detector_cache] Scope guards passed: no test IDs, no standard corruptions touched.")

    # ---- Load frozen Model A + both frozen probes ----
    model = load_model_a(device=device)
    probe1 = load_checkpoint("layer1", device=device)
    probe2 = load_checkpoint("layer2", device=device)
    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert all(not p.requires_grad for p in probe1.parameters())
    assert all(not p.requires_grad for p in probe2.parameters())
    print("[extract_detector_cache] Model A + probe1(layer1) + probe2(layer2) loaded and confirmed frozen.")

    probe_checkpoints_meta = {}
    for layer_name in ("layer1", "layer2"):
        ckpt = torch.load(probes_checkpoint_path(layer_name), map_location="cpu", weights_only=False)
        probe_checkpoints_meta[layer_name] = {
            "path": str(probes_checkpoint_path(layer_name)),
            "best_epoch": ckpt["best_epoch"],
            "best_val_loss": ckpt["best_val_loss"],
            "best_val_accuracy": ckpt["best_val_accuracy"],
        }

    for pool_name, records in (("detector_train", train_records), ("detector_val", val_records)):
        print(f"\n[extract_detector_cache] Extracting {pool_name} ({len(records)} records) ...")
        result = detector_cache.extract_detector_cache(model, probe1, probe2, device, records)
        print(f"  -> done in {result.wall_time_seconds:.2f}s")
        detector_cache.save_detector_cache(result, pool_name)

        provenance = {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "hardware": hardware_report(device),
            "pool_name": pool_name,
            "num_records": result.num_records,
            "extraction_wall_time_seconds": result.wall_time_seconds,
            "model_a": {"hub_spec": config.HUB_SPEC, "entrypoint": config.MODEL_ENTRYPOINT},
            "probe_checkpoints": probe_checkpoints_meta,
            "normalization": {"mean": config.CIFAR10_MEAN, "std": config.CIFAR10_STD},
            "detector_split_file": str(splits.SPLIT_FILE),
            "detector_split_seed": split.seed,
            "corruption_names_used": sorted({r.corruption for r in records}),
            "severities_used": sorted({r.severity for r in records if r.severity > 0}),
            "corruption_code_mapping": detector_cache.CORRUPTION_TO_CODE,
        }
        detector_cache.save_provenance(pool_name, provenance)
        print(f"  -> cache + provenance saved to {detector_cache.DETECTOR_CACHE_DIR}")

    print("\n[extract_detector_cache] Done.")
    return 0


def probes_checkpoint_path(layer_name: str):
    from failsense.probes import checkpoint_path_for

    return checkpoint_path_for(layer_name)


if __name__ == "__main__":
    sys.exit(main())
