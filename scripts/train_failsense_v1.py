#!/usr/bin/env python
"""Train FailSense V1 on the existing detector_train (80,000) / detector_val
(12,000) caches. No new feature extraction from images -- everything
needed (pooled layer1/2/3, probe1/probe2/final logits, labels, failure
labels, severities) is already cached.

=====================================================================
HYPERPARAMETERS AND CHECKPOINT-SELECTION CRITERION, PREDECLARED HERE
BEFORE ANY TRAINING CALL (exactly as specified):
  - Input: 148 features = 112 standardized representation (pooled
    layer1/2/3) + 30 raw probability (probe1/probe2/final softmax) + 6
    raw disagreement (3 pairwise L1 + 3 pairwise agreement indicators).
    Standardization stats fit on TRAINING data only, saved with the
    checkpoint.
  - Architecture: 3 branches (Linear(112,32), Linear(30,16),
    Linear(6,8), all +ReLU) -> concat(56) -> Linear(56,32)+ReLU ->
    Linear(32,1). No dropout. Verified at 6,025 trainable parameters
    before training (see failsense_v1.py's smoke-tested parameter count).
  - Target: failure_label (1 = Model A incorrect, 0 = correct) directly.
  - Loss: BCEWithLogitsLoss, unweighted.
  - Optimizer: AdamW, lr=1e-3, weight_decay=1e-4.
  - Batch size: 256. Max epochs: 100. Patience: 15. Seed: 42. FP32.
  - Checkpoint-selection criterion: LOWEST validation AURC on the
    CORRUPTED-ONLY validation subset (severity>0), computed every epoch
    via the already-verified failsense.metrics.aurc -- NOT lowest BCE
    loss (unlike the probes/ConfidNet stages).
=====================================================================

NOTE (post-hoc reorganization): renamed from train_failsense.py (and its
slurm wrapper from failsense-train-v1.slurm's old script reference) to
train_failsense_v1.py, to keep V1/V2 script names consistently
version-specific. This script was NOT re-run as part of that
reorganization (it writes only to reports/failsense_v1_training_summary.json
and .runtime/checkpoints/, neither of which moved) -- no retraining
occurred, the existing checkpoint and training history are unchanged.
"""
from __future__ import annotations

import datetime
import json
import sys

import _bootstrap  # noqa: F401

import numpy as np
import torch

from failsense import config, detector_cache, failsense_v1, metrics, splits
from failsense.probes import load_checkpoint as load_probe_checkpoint

# ---- Predeclared hyperparameters (see module docstring) ----
MAX_EPOCHS = 100
PATIENCE = 15
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
SEED = 42


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_failsense_v1] device = {device}")
    print(f"[train_failsense_v1] Predeclared hyperparameters: max_epochs={MAX_EPOCHS}, patience={PATIENCE}, "
          f"batch_size={BATCH_SIZE}, lr={LEARNING_RATE}, weight_decay={WEIGHT_DECAY}, seed={SEED}, "
          f"selection_criterion=lowest corrupted-validation AURC")

    # ---- Load existing caches (read-only reuse; no new extraction) ----
    train_cache = detector_cache.load_detector_cache("detector_train")
    val_cache = detector_cache.load_detector_cache("detector_val")
    split = splits.load_split()

    # ---- Split isolation re-check ----
    test_id_set = set(split.test_ids.tolist())
    assert test_id_set.isdisjoint(set(train_cache.image_ids.tolist()))
    assert test_id_set.isdisjoint(set(val_cache.image_ids.tolist()))
    print("[train_failsense_v1] Split isolation verified: no detector-test IDs in either cache.")

    # ---- Feature construction + verification ----
    repr_tr = failsense_v1.build_representation_features(train_cache)
    standardization = failsense_v1.fit_standardization(repr_tr)  # TRAIN stats only
    print(f"[train_failsense_v1] Standardization fit on {len(repr_tr)} training samples "
          f"(112-dim mean/std, saved with checkpoint).")

    train_features = failsense_v1.build_all_features(train_cache, standardization)
    val_features = failsense_v1.build_all_features(val_cache, standardization)
    assert train_features.shape == (80_000, 148), f"Unexpected train feature shape: {train_features.shape}"
    assert val_features.shape == (12_000, 148), f"Unexpected val feature shape: {val_features.shape}"
    print(f"[train_failsense_v1] Feature shapes verified: train={train_features.shape}, val={val_features.shape}")

    # ---- Explicit no-leakage confirmation ----
    # The 148-dim feature vector is built ONLY from build_representation_features /
    # build_probability_features / build_disagreement_features, none of which read
    # labels, failure_labels, corruption codes, or severities -- confirmed by
    # inspecting their signatures (they take only pooled features + logits).
    print("[train_failsense_v1] No-leakage check: feature builders take only pooled features + classifier logits; "
          "labels/failure_labels/corruption/severity are never read by them (by construction, verified by code "
          "inspection of failsense_v1.build_* signatures).")

    train_targets = train_cache.failure_labels.astype(np.float32)
    val_targets = val_cache.failure_labels.astype(np.float32)
    val_is_corrupted = val_cache.severities > 0
    print(f"[train_failsense_v1] Train failure rate: {train_targets.mean()*100:.2f}%, "
          f"Val failure rate: {val_targets.mean()*100:.2f}% "
          f"(clean n={int((~val_is_corrupted).sum())}, corrupted n={int(val_is_corrupted.sum())})")

    # ---- Train ----
    model, result = failsense_v1.train_failsense(
        train_features=train_features,
        train_targets=train_targets,
        val_features=val_features,
        val_targets=val_targets,
        val_is_corrupted=val_is_corrupted,
        device=device,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
        batch_size=BATCH_SIZE,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        seed=SEED,
    )
    print(f"[train_failsense_v1] Stopped at epoch {len(result.epochs)}/{result.max_epochs} "
          f"(early_stopped={result.early_stopped}), best_epoch={result.best_epoch}, "
          f"best_val_aurc_corrupted={result.best_val_aurc_corrupted:.6f}, "
          f"params={result.num_parameters}, train_time={result.train_wall_time_seconds:.2f}s")

    # ---- Parameter count verification ----
    probe1 = load_probe_checkpoint("layer1", device=device)
    probe2 = load_probe_checkpoint("layer2", device=device)
    probe_params = sum(p.numel() for p in probe1.parameters()) + sum(p.numel() for p in probe2.parameters())
    total_with_probes = result.num_parameters + probe_params
    print(f"[train_failsense_v1] Parameter count check: FailSense trainable={result.num_parameters} "
          f"(expected 6025), + frozen probes={probe_params} (expected 500) = {total_with_probes} "
          f"(expected 6525)")
    assert result.num_parameters == 6025, f"Expected 6025 trainable params, got {result.num_parameters}"
    assert probe_params == 500, f"Expected 500 frozen probe params, got {probe_params}"

    # ---- Save checkpoint (includes standardization stats) ----
    ckpt_path = failsense_v1.save_checkpoint(
        model, standardization, extra={"best_epoch": result.best_epoch, "best_val_aurc_corrupted": result.best_val_aurc_corrupted}
    )
    result.checkpoint_path = str(ckpt_path)
    print(f"[train_failsense_v1] Saved checkpoint (incl. standardization stats) to {ckpt_path}")

    # ---- Reload verification: bit-exact predictions ----
    reloaded_model, reloaded_stats = failsense_v1.load_checkpoint(device)
    assert np.array_equal(reloaded_stats.mean, standardization.mean)
    assert np.array_equal(reloaded_stats.std, standardization.std)
    with torch.no_grad():
        r_v, p_v, d_v = failsense_v1.split_features(val_features)
        r_t, p_t, d_t = (torch.from_numpy(x).float().to(device) for x in (r_v, p_v, d_v))
        original_probs = model.failure_probability(r_t, p_t, d_t).cpu().numpy()
        reloaded_probs = reloaded_model.failure_probability(r_t, p_t, d_t).cpu().numpy()
    max_diff = float(np.max(np.abs(original_probs - reloaded_probs)))
    print(f"[train_failsense_v1] Reload verification: max_abs_diff={max_diff:.3e}")
    assert max_diff < 1e-6, "Reloaded FailSense does not reproduce the trained model's predictions!"

    frozen_ok = all(not p.requires_grad for p in reloaded_model.parameters())
    assert frozen_ok
    print(f"[train_failsense_v1] Reloaded checkpoint frozen: {frozen_ok}")

    report = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device": str(device),
        "hyperparameters": {
            "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY, "seed": SEED,
            "optimizer": "AdamW", "loss": "BCEWithLogitsLoss (unweighted)",
            "checkpoint_selection_criterion": "lowest corrupted-validation AURC",
            "dropout": "none", "precision": "FP32",
        },
        "architecture": {
            "feature_dim": 148,
            "branches": "repr Linear(112,32)+ReLU | prob Linear(30,16)+ReLU | disagree Linear(6,8)+ReLU "
                        "-> concat(56) -> fusion Linear(56,32)+ReLU -> output Linear(32,1)",
            "num_trainable_parameters": result.num_parameters,
            "num_frozen_probe_parameters": probe_params,
            "num_total_parameters_incl_frozen_probes": total_with_probes,
            "expected_trainable": 6025, "expected_total_with_probes": 6525,
            "trainable_matches_expected": result.num_parameters == 6025,
            "total_matches_expected": total_with_probes == 6525,
        },
        "feature_verification": {
            "train_feature_shape": list(train_features.shape),
            "val_feature_shape": list(val_features.shape),
            "all_finite": bool(np.all(np.isfinite(train_features)) and np.all(np.isfinite(val_features))),
            "representation_dim": 112, "probability_dim": 30, "disagreement_dim": 6, "total_dim": 148,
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
    out_path = config.REPORTS_DIR / "failsense_v1_training_summary.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[train_failsense_v1] Wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
