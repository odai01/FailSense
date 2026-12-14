#!/usr/bin/env python
"""Train FailSense V3 (feature-group dropout) on the existing
detector_train (80,000) / detector_val (12,000) caches -- the SAME caches
used for V1/V2. No new feature extraction from images.

Architecture is FailSenseV1 ITSELF, reused unchanged (same 6,025
trainable params) -- V3 only changes what the TRAINING batches look like
(feature-group masking), never the model class, loss, optimizer,
hyperparameters or checkpoint-selection criterion. See
failsense_v3.py's module docstring for the full masking specification and
its explicitly-noted limitations (joint prob+disagree masking to avoid
leakage; off-manifold mean-filled combinations).

Does NOT touch FailSense V1/V2's checkpoints or results, or the ablation
checkpoints/results.

=====================================================================
MASKING SPECIFICATION (predeclared before any training call):
  - Intermediate representation (layer1+2, 48-dim): masked (replaced by
    its post-standardization train-mean, i.e. 0) independently per
    sample with probability 1/3.
  - Probability (30-dim) + disagreement (6-dim): masked TOGETHER via a
    SINGLE SHARED Bernoulli(1/3) draw per sample (never independently).
  - Final-layer representation (layer3, 64-dim): NEVER masked.
  - No masking at inference or during validation (incl. the per-epoch
    validation pass used for checkpoint selection).
  - No inverted-dropout rescaling anywhere.

HYPERPARAMETERS AND CHECKPOINT-SELECTION CRITERION -- IDENTICAL TO V1:
  - Optimizer: AdamW, lr=1e-3, weight_decay=1e-4.
  - Batch size: 256. Max epochs: 100. Patience: 15. Seed: 42. FP32.
  - Loss: BCEWithLogitsLoss, unweighted. Target: failure_label directly.
  - Checkpoint-selection criterion: LOWEST validation AURC on the
    CORRUPTED-ONLY validation subset (severity>0), computed WITHOUT
    masking, same as V1.

Only this ONE configuration is run -- no hyperparameter sweep, per
instructions.
=====================================================================
"""
from __future__ import annotations

import datetime
import json
import sys

import _bootstrap  # noqa: F401

import numpy as np
import torch

from failsense import config, detector_cache, failsense_v1, failsense_v3, splits
from failsense.probes import load_checkpoint as load_probe_checkpoint

MAX_EPOCHS = 100
PATIENCE = 15
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
SEED = 42


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_failsense_v3] device = {device}")
    print(f"[train_failsense_v3] Masking: intermediate-repr p={failsense_v3.MASK_PROB:.4f} (independent), "
          f"prob+disagree p={failsense_v3.MASK_PROB:.4f} (SHARED draw), final-layer p=0 (never masked)")
    print(f"[train_failsense_v3] Hyperparameters (identical to V1): max_epochs={MAX_EPOCHS}, patience={PATIENCE}, "
          f"batch_size={BATCH_SIZE}, lr={LEARNING_RATE}, weight_decay={WEIGHT_DECAY}, seed={SEED}, "
          f"selection_criterion=lowest corrupted-validation AURC (computed WITHOUT masking)")

    # ---- REQUIRED VERIFICATION: masking behavior, before any training ----
    masking_check = failsense_v3.verify_masking_behavior(device)
    print(f"[train_failsense_v3] Masking behavior verification: {json.dumps(masking_check, indent=2)}")
    assert masking_check["all_checks_passed"], "Masking behavior verification FAILED -- aborting before training."

    # ---- Load existing caches (read-only reuse; no new extraction) ----
    train_cache = detector_cache.load_detector_cache("detector_train")
    val_cache = detector_cache.load_detector_cache("detector_val")
    split = splits.load_split()

    test_id_set = set(split.test_ids.tolist())
    assert test_id_set.isdisjoint(set(train_cache.image_ids.tolist()))
    assert test_id_set.isdisjoint(set(val_cache.image_ids.tolist()))
    print("[train_failsense_v3] Split isolation verified: no detector-test IDs in either cache.")

    # ---- Feature construction (reused, unchanged, from failsense_v1) ----
    repr_tr = failsense_v1.build_representation_features(train_cache)
    standardization = failsense_v1.fit_standardization(repr_tr)  # TRAIN stats only, IDENTICAL procedure to V1
    mean_fill = failsense_v3.fit_mean_fill_stats(train_cache)     # NEW: train-set mean of raw prob/disagree
    print(f"[train_failsense_v3] Standardization fit on {len(repr_tr)} training samples (112-dim mean/std).")
    print(f"[train_failsense_v3] Mean-fill stats fit on {len(repr_tr)} training samples: "
          f"prob_mean_fill shape={mean_fill.prob_mean_fill.shape} (sums to {mean_fill.prob_mean_fill.sum():.4f}, "
          f"expected ~3.0 since each of 3 softmax blocks sums to 1), "
          f"disagree_mean_fill shape={mean_fill.disagree_mean_fill.shape}")

    train_features = failsense_v1.build_all_features(train_cache, standardization)
    val_features = failsense_v1.build_all_features(val_cache, standardization)
    assert train_features.shape == (80_000, 148), f"Unexpected train feature shape: {train_features.shape}"
    assert val_features.shape == (12_000, 148), f"Unexpected val feature shape: {val_features.shape}"
    print(f"[train_failsense_v3] Feature shapes verified: train={train_features.shape}, val={val_features.shape}")

    print("[train_failsense_v3] No-leakage check: feature builders and mean-fill stats read only pooled "
          "features + classifier logits; labels/failure_labels/corruption/severity are never read by them.")

    train_targets = train_cache.failure_labels.astype(np.float32)
    val_targets = val_cache.failure_labels.astype(np.float32)
    val_is_corrupted = val_cache.severities > 0
    print(f"[train_failsense_v3] Train failure rate: {train_targets.mean()*100:.2f}%, "
          f"Val failure rate: {val_targets.mean()*100:.2f}% "
          f"(clean n={int((~val_is_corrupted).sum())}, corrupted n={int(val_is_corrupted.sum())})")

    # ---- Train ----
    model, result, empirical_mask_rates = failsense_v3.train_failsense_v3(
        train_features=train_features, train_targets=train_targets,
        val_features=val_features, val_targets=val_targets, val_is_corrupted=val_is_corrupted,
        mean_fill=mean_fill, device=device,
        max_epochs=MAX_EPOCHS, patience=PATIENCE, batch_size=BATCH_SIZE,
        lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, seed=SEED,
    )
    print(f"[train_failsense_v3] Stopped at epoch {len(result.epochs)}/{result.max_epochs} "
          f"(early_stopped={result.early_stopped}), best_epoch={result.best_epoch}, "
          f"best_val_aurc_corrupted={result.best_val_aurc_corrupted:.6f}, "
          f"params={result.num_parameters}, train_time={result.train_wall_time_seconds:.2f}s")
    print(f"[train_failsense_v3] Empirical masking rates over {empirical_mask_rates['total_training_samples_seen']} "
          f"training samples seen: intermediate_repr={empirical_mask_rates['intermediate_repr']:.4f}, "
          f"prob_disagree={empirical_mask_rates['prob_disagree']:.4f} (target={empirical_mask_rates['target']:.4f})")

    # ---- Parameter count verification: MUST equal V1's exactly (same class reused) ----
    probe1 = load_probe_checkpoint("layer1", device=device)
    probe2 = load_probe_checkpoint("layer2", device=device)
    probe_params = sum(p.numel() for p in probe1.parameters()) + sum(p.numel() for p in probe2.parameters())
    total_with_probes = result.num_parameters + probe_params
    print(f"[train_failsense_v3] Parameter count check: trainable={result.num_parameters} (expected 6025, "
          f"SAME as V1 since FailSenseV1 is reused unchanged), + frozen probes={probe_params} "
          f"(expected 500) = {total_with_probes} (expected 6525)")
    assert result.num_parameters == 6025, f"Expected 6025 trainable params, got {result.num_parameters}"
    assert probe_params == 500

    # ---- Save checkpoint (includes standardization stats AND mean-fill stats) ----
    ckpt_path = failsense_v3.save_checkpoint(
        model, standardization, mean_fill,
        extra={"best_epoch": result.best_epoch, "best_val_aurc_corrupted": result.best_val_aurc_corrupted},
    )
    result.checkpoint_path = str(ckpt_path)
    print(f"[train_failsense_v3] Saved checkpoint to {ckpt_path}")
    print(f"[train_failsense_v3] FailSense V1/V2/ablation checkpoints untouched by this script.")

    # ---- Reload verification: bit-exact predictions on FULL (unmasked) features ----
    reloaded_model, reloaded_stats, reloaded_mean_fill = failsense_v3.load_checkpoint(device)
    assert np.array_equal(reloaded_stats.mean, standardization.mean)
    assert np.array_equal(reloaded_stats.std, standardization.std)
    assert np.array_equal(reloaded_mean_fill.prob_mean_fill, mean_fill.prob_mean_fill)
    assert np.array_equal(reloaded_mean_fill.disagree_mean_fill, mean_fill.disagree_mean_fill)
    with torch.no_grad():
        r_v, p_v, d_v = failsense_v1.split_features(val_features)
        r_t, p_t, d_t = (torch.from_numpy(x).float().to(device) for x in (r_v, p_v, d_v))
        original_probs = model.failure_probability(r_t, p_t, d_t).cpu().numpy()
        reloaded_probs = reloaded_model.failure_probability(r_t, p_t, d_t).cpu().numpy()
    max_diff = float(np.max(np.abs(original_probs - reloaded_probs)))
    print(f"[train_failsense_v3] Reload verification (unmasked features): max_abs_diff={max_diff:.3e}")
    assert max_diff < 1e-6

    frozen_ok = all(not p.requires_grad for p in reloaded_model.parameters())
    assert frozen_ok

    report = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device": str(device),
        "masking_spec": {
            "intermediate_repr_mask_prob": failsense_v3.MASK_PROB,
            "prob_disagree_mask_prob": failsense_v3.MASK_PROB,
            "prob_disagree_shared_draw": True,
            "final_layer_mask_prob": 0.0,
            "fill_value": "training-set mean (0 for standardized representation; precomputed raw means for probability/disagreement)",
            "rescaling": "none",
            "masking_at_inference_or_validation": False,
        },
        "masking_behavior_verification": masking_check,
        "empirical_masking_rates_during_training": empirical_mask_rates,
        "hyperparameters": {
            "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY, "seed": SEED,
            "optimizer": "AdamW", "loss": "BCEWithLogitsLoss (unweighted)",
            "checkpoint_selection_criterion": "lowest corrupted-validation AURC (no masking)",
            "dropout_elementwise": "none (only the feature-group masking above)", "precision": "FP32",
            "identical_to_v1_except_masking": True,
        },
        "architecture": {
            "feature_dim": 148,
            "model_class": "FailSenseV1 (reused unchanged)",
            "num_trainable_parameters": result.num_parameters,
            "num_frozen_probe_parameters": probe_params,
            "num_total_parameters_incl_frozen_probes": total_with_probes,
            "expected_trainable": 6025, "expected_total_with_probes": 6525,
            "trainable_matches_expected": result.num_parameters == 6025,
        },
        "feature_verification": {
            "train_feature_shape": list(train_features.shape), "val_feature_shape": list(val_features.shape),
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
    out_path = config.REPORTS_DIR / "failsense_v3_training_summary.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[train_failsense_v3] Wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
