#!/usr/bin/env python
"""Extract + cache GAP'd intermediate features, train linear probes, report everything.

Scope (per instructions):
  - Features extracted (via global average pooling) from layer1, layer2, layer3.
  - Cached to disk so the frozen backbone is never re-run for the same split.
  - A NEW stratified 45,000/5,000 split of the 50,000 CIFAR-10 TRAINING
    images (seed 42) -- separate from, and never touching, the detector
    split over the TEST set or any CIFAR-10-C data.
  - Linear probes trained on layer1 and layer2 ONLY.
  - layer3 features are extracted and cached but NOT probed here -- retained
    for future ConfidNet / FailSense (Model B) experiments.
  - Model A stays frozen throughout (feature extraction is a forward pass
    under torch.no_grad(); only the tiny probe nn.Linear layers are trained).

Writes FailSense/reports/probes_summary.json.
"""
from __future__ import annotations

import datetime
import json
import sys

import _bootstrap  # noqa: F401

import numpy as np
import torch

from failsense import config, features, probes, splits
from failsense.data import get_cifar10_dataset
from failsense.model import load_model_a

EXTRACTED_LAYERS = ("layer1", "layer2", "layer3")
PROBED_LAYERS = ("layer1", "layer2")  # layer3 is retained/cached only, not probed


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[run_probe_pipeline] device = {device}")

    # ---- Probe split over the 50,000-image CIFAR-10 TRAINING set ----
    clean_train = get_cifar10_dataset(train=True, download=False)
    train_labels_full = np.array(clean_train.targets, dtype=np.int64)
    probe_split = splits.compute_probe_split(train_labels_full, seed=42)
    splits.save_probe_split(probe_split)
    leakage = splits.check_no_leakage_probe(probe_split)
    print("[run_probe_pipeline] Probe split leakage check:")
    print(json.dumps(leakage, indent=2))
    assert leakage["train_val_disjoint"] and leakage["union_covers_all_ids"]

    # ---- Model A (frozen) ----
    model = load_model_a(device=device, layer_names=config.INTERMEDIATE_LAYERS)
    assert all(not p.requires_grad for p in model.backbone.parameters()), "Model A must stay frozen"

    # ---- Feature extraction (cached) ----
    extraction_timing = {}
    cached = {}
    for split_name, ids in (("probe_train", probe_split.train_ids), ("probe_val", probe_split.val_ids)):
        if features.extraction_cache_exists(split_name):
            print(f"[run_probe_pipeline] Using cached features for {split_name} ({len(ids)} images)")
            result = features.load_extraction(split_name, EXTRACTED_LAYERS)
            extraction_timing[split_name] = {"wall_time_seconds": None, "source": "cache"}
        else:
            print(f"[run_probe_pipeline] Extracting features for {split_name} ({len(ids)} images) ...")
            result = features.extract_features(model, device, ids, EXTRACTED_LAYERS, train_split=True)
            features.save_extraction(result, split_name)
            print(f"  -> done in {result.wall_time_seconds:.2f}s")
            extraction_timing[split_name] = {"wall_time_seconds": result.wall_time_seconds, "source": "computed"}
        cached[split_name] = result

    feature_dims = {layer: int(cached["probe_train"].features[layer].shape[1]) for layer in EXTRACTED_LAYERS}
    print(f"[run_probe_pipeline] Feature dims (post-GAP): {feature_dims}")

    # ---- Train linear probes on layer1, layer2 only ----
    probe_results = {}
    for layer in PROBED_LAYERS:
        print(f"\n[run_probe_pipeline] Training linear probe on {layer} (in_features={feature_dims[layer]}) ...")
        _, result = probes.train_probe(
            layer_name=layer,
            train_features=cached["probe_train"].features[layer],
            train_labels=cached["probe_train"].labels,
            val_features=cached["probe_val"].features[layer],
            val_labels=cached["probe_val"].labels,
            device=device,
        )
        probe_results[layer] = result
        print(
            f"[run_probe_pipeline] {layer}: val_acc={result.val_accuracy:.2f}%, "
            f"val_loss={result.val_loss:.4f}, params={result.num_parameters}, "
            f"train_time={result.train_wall_time_seconds:.2f}s"
        )

    # ---- Report ----
    report = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device": str(device),
        "model_a_frozen_confirmed": all(not p.requires_grad for p in model.backbone.parameters()),
        "normalization_used": {"mean": config.CIFAR10_MEAN, "std": config.CIFAR10_STD},
        "probe_split": {
            "population": "CIFAR-10 TRAINING set image IDs (0-49999)",
            "seed": probe_split.seed,
            "train_size": len(probe_split.train_ids),
            "val_size": len(probe_split.val_ids),
        },
        "probe_split_leakage_check": leakage,
        "feature_extraction": {
            "layers_extracted": list(EXTRACTED_LAYERS),
            "pooling": "global average pooling (F.adaptive_avg_pool2d -> 1x1 -> flatten)",
            "feature_dims": feature_dims,
            "timing": extraction_timing,
            "cache_dir": str(features.FEATURE_CACHE_DIR),
        },
        "probes_trained": list(PROBED_LAYERS),
        "layer3_status": "features extracted and cached; NOT probed here (retained for future ConfidNet/FailSense use)",
        "probe_results": {
            layer: {
                "architecture": f"nn.Linear(in_features={r.in_features}, out_features={config.NUM_CLASSES})",
                "num_parameters": r.num_parameters,
                "optimizer": "Adam(lr=1e-3)",
                "num_epochs": len(r.epochs),
                "val_accuracy_percent": r.val_accuracy,
                "val_loss": r.val_loss,
                "train_wall_time_seconds": r.train_wall_time_seconds,
                "training_curve": [
                    {"epoch": e.epoch, "train_loss": e.train_loss, "train_accuracy_percent": e.train_accuracy}
                    for e in r.epochs
                ],
            }
            for layer, r in probe_results.items()
        },
        "data_accessed": "CIFAR-10 TRAINING set only (probe_train + probe_val subsets); "
        "no detector validation/test images, no CIFAR-10-C, touched by this run.",
    }

    out_path = config.REPORTS_DIR / "probes_summary.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[run_probe_pipeline] Wrote report to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
