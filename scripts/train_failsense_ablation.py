#!/usr/bin/env python
"""Train ONE FailSense ablation configuration (repr_only | repr_prob |
prob_disagree) on the existing detector_train (80,000) / detector_val
(12,000) caches -- the SAME caches used for FailSense V1. No new feature
extraction from images.

Does NOT touch FailSense V1 or V2's checkpoints or results. Each ablation
config gets its own checkpoint (.runtime/checkpoints/failsense_ablation_
<config>_best.pt) and its own training-summary report
(reports/failsense_ablation_<config>_training_summary.json).

=====================================================================
HYPERPARAMETERS AND CHECKPOINT-SELECTION CRITERION -- IDENTICAL TO V1,
predeclared here before any training call, per review instructions
("keep the original checkpoint-selection protocol for fair comparison"):
  - Optimizer: AdamW, lr=1e-3, weight_decay=1e-4.
  - Batch size: 256. Max epochs: 100. Patience: 15. Seed: 42. FP32.
  - Loss: BCEWithLogitsLoss, unweighted. Target: failure_label directly.
  - Checkpoint-selection criterion: LOWEST validation AURC on the
    CORRUPTED-ONLY validation subset (severity>0), same as V1.

Architecture differs ONLY in which feature groups/branches are present
(see failsense_ablations.py's module docstring for the full rationale and
the explicitly-documented parameter-count confound).
=====================================================================
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys

import _bootstrap  # noqa: F401

import numpy as np
import torch

from failsense import config, detector_cache, failsense_ablations, failsense_v1, splits
from failsense.probes import load_checkpoint as load_probe_checkpoint

MAX_EPOCHS = 100
PATIENCE = 15
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
SEED = 42


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, choices=failsense_ablations.ABLATION_CONFIG_NAMES)
    args = parser.parse_args()
    config_name = args.config

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_failsense_ablation:{config_name}] device = {device}")
    spec = failsense_ablations.ABLATION_CONFIGS[config_name]
    print(f"[train_failsense_ablation:{config_name}] spec = {spec}")
    print(f"[train_failsense_ablation:{config_name}] Hyperparameters (identical to V1): "
          f"max_epochs={MAX_EPOCHS}, patience={PATIENCE}, batch_size={BATCH_SIZE}, lr={LEARNING_RATE}, "
          f"weight_decay={WEIGHT_DECAY}, seed={SEED}, selection_criterion=lowest corrupted-validation AURC")

    train_cache = detector_cache.load_detector_cache("detector_train")
    val_cache = detector_cache.load_detector_cache("detector_val")
    split = splits.load_split()

    test_id_set = set(split.test_ids.tolist())
    assert test_id_set.isdisjoint(set(train_cache.image_ids.tolist()))
    assert test_id_set.isdisjoint(set(val_cache.image_ids.tolist()))
    print(f"[train_failsense_ablation:{config_name}] Split isolation verified: no detector-test IDs in either cache.")

    repr_stats = failsense_ablations.fit_ablation_standardization(train_cache, config_name)
    if repr_stats is not None:
        print(f"[train_failsense_ablation:{config_name}] Standardization fit on {len(train_cache.image_ids)} "
              f"training samples ({len(repr_stats.mean)}-dim mean/std, saved with checkpoint).")
    else:
        print(f"[train_failsense_ablation:{config_name}] No representation branch -- no standardization needed.")

    train_features = failsense_ablations.build_ablation_features(train_cache, config_name, repr_stats)
    val_features = failsense_ablations.build_ablation_features(val_cache, config_name, repr_stats)
    expected_dim = train_features.shape[1]
    assert train_features.shape == (80_000, expected_dim), f"Unexpected train feature shape: {train_features.shape}"
    assert val_features.shape == (12_000, expected_dim), f"Unexpected val feature shape: {val_features.shape}"
    print(f"[train_failsense_ablation:{config_name}] Feature shapes verified: train={train_features.shape}, "
          f"val={val_features.shape}")

    print(f"[train_failsense_ablation:{config_name}] No-leakage check: feature builders (reused unchanged from "
          f"failsense_v1) take only pooled features + classifier logits; labels/failure_labels/corruption/"
          f"severity are never read by them (by construction, verified by code inspection).")

    train_targets = train_cache.failure_labels.astype(np.float32)
    val_targets = val_cache.failure_labels.astype(np.float32)
    val_is_corrupted = val_cache.severities > 0
    print(f"[train_failsense_ablation:{config_name}] Train failure rate: {train_targets.mean()*100:.2f}%, "
          f"Val failure rate: {val_targets.mean()*100:.2f}% "
          f"(clean n={int((~val_is_corrupted).sum())}, corrupted n={int(val_is_corrupted.sum())})")

    model, result = failsense_ablations.train_ablation(
        config_name=config_name,
        train_features=train_features, train_targets=train_targets,
        val_features=val_features, val_targets=val_targets, val_is_corrupted=val_is_corrupted,
        device=device, max_epochs=MAX_EPOCHS, patience=PATIENCE, batch_size=BATCH_SIZE,
        lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, seed=SEED,
    )
    print(f"[train_failsense_ablation:{config_name}] Stopped at epoch {len(result.epochs)}/{result.max_epochs} "
          f"(early_stopped={result.early_stopped}), best_epoch={result.best_epoch}, "
          f"best_val_aurc_corrupted={result.best_val_aurc_corrupted:.6f}, "
          f"params={result.num_parameters}, train_time={result.train_wall_time_seconds:.2f}s")

    expected_params = failsense_ablations.EXPECTED_TRAINABLE_PARAMS[config_name]
    print(f"[train_failsense_ablation:{config_name}] Parameter count check: trainable={result.num_parameters} "
          f"(expected {expected_params})")
    assert result.num_parameters == expected_params, (
        f"Expected {expected_params} trainable params for {config_name}, got {result.num_parameters}"
    )

    probe1 = load_probe_checkpoint("layer1", device=device)
    probe2 = load_probe_checkpoint("layer2", device=device)
    probe_params = sum(p.numel() for p in probe1.parameters()) + sum(p.numel() for p in probe2.parameters())
    assert probe_params == 500

    ckpt_path = failsense_ablations.save_checkpoint(
        model, repr_stats, extra={"best_epoch": result.best_epoch, "best_val_aurc_corrupted": result.best_val_aurc_corrupted}
    )
    result.checkpoint_path = str(ckpt_path)
    print(f"[train_failsense_ablation:{config_name}] Saved checkpoint to {ckpt_path}")
    print(f"[train_failsense_ablation:{config_name}] FailSense V1/V2 checkpoints untouched: "
          f"{failsense_v1.CHECKPOINT_PATH} and .runtime/checkpoints/failsense_v2_best.pt not referenced by this script.")

    reloaded_model, reloaded_stats = failsense_ablations.load_checkpoint(config_name, device)
    if repr_stats is not None:
        assert np.array_equal(reloaded_stats.mean, repr_stats.mean)
        assert np.array_equal(reloaded_stats.std, repr_stats.std)
    with torch.no_grad():
        x_t = torch.from_numpy(val_features).float().to(device)
        original_probs = model.failure_probability(x_t).cpu().numpy()
        reloaded_probs = reloaded_model.failure_probability(x_t).cpu().numpy()
    max_diff = float(np.max(np.abs(original_probs - reloaded_probs)))
    print(f"[train_failsense_ablation:{config_name}] Reload verification: max_abs_diff={max_diff:.3e}")
    assert max_diff < 1e-6, "Reloaded ablation model does not reproduce the trained model's predictions!"

    frozen_ok = all(not p.requires_grad for p in reloaded_model.parameters())
    assert frozen_ok

    report = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device": str(device),
        "config_name": config_name,
        "config_spec": spec,
        "hyperparameters": {
            "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY, "seed": SEED,
            "optimizer": "AdamW", "loss": "BCEWithLogitsLoss (unweighted)",
            "checkpoint_selection_criterion": "lowest corrupted-validation AURC",
            "dropout": "none", "precision": "FP32", "identical_to_v1": True,
        },
        "architecture": {
            "feature_dim": expected_dim,
            "num_trainable_parameters": result.num_parameters,
            "expected_trainable_parameters": expected_params,
            "trainable_matches_expected": result.num_parameters == expected_params,
        },
        "feature_verification": {
            "train_feature_shape": list(train_features.shape),
            "val_feature_shape": list(val_features.shape),
            "all_finite": bool(np.all(np.isfinite(train_features)) and np.all(np.isfinite(val_features))),
        },
        "split_isolation": {"detector_test_ids_in_train": False, "detector_test_ids_in_val": False},
        "training_result": {
            "epochs_run": len(result.epochs), "max_epochs": result.max_epochs, "patience": result.patience,
            "early_stopped": result.early_stopped, "best_epoch": result.best_epoch,
            "best_val_aurc_corrupted": result.best_val_aurc_corrupted,
            "train_wall_time_seconds": result.train_wall_time_seconds, "checkpoint_path": result.checkpoint_path,
        },
        "training_curve": [
            {
                "epoch": e.epoch, "train_bce": e.train_bce,
                "val_bce_corrupted": e.val_bce_corrupted, "val_auroc_corrupted": e.val_auroc_corrupted,
                "val_auprc_corrupted": e.val_auprc_corrupted, "val_aurc_corrupted": e.val_aurc_corrupted,
                "val_bce_clean": e.val_bce_clean, "val_auroc_clean": e.val_auroc_clean,
                "val_auprc_clean": e.val_auprc_clean, "val_aurc_clean": e.val_aurc_clean,
                "is_best": e.is_best,
            }
            for e in result.epochs
        ],
        "reload_verification": {"max_abs_diff": max_diff, "passed": max_diff < 1e-6},
        "frozen_parameter_check": frozen_ok,
        "train_failure_rate_percent": float(train_targets.mean() * 100),
        "val_failure_rate_percent": float(val_targets.mean() * 100),
    }
    out_path = config.REPORTS_DIR / f"failsense_ablation_{config_name}_training_summary.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[train_failsense_ablation:{config_name}] Wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
