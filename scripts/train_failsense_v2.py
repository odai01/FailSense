#!/usr/bin/env python
"""Train FailSense V2 (MCP-anchored residual learning) on the existing
detector_train (80,000) / detector_val (12,000) caches -- the SAME caches
used for FailSense V1. No new feature extraction from images.

FailSense V1's module, checkpoint (.runtime/checkpoints/failsense_v1_best.pt)
and results are NOT touched by this script.

=====================================================================
ARCHITECTURE: failure_logit = logit(1 - MCP) + residual_network(features)
  - MCP anchor: a CONSTANT per sample, computed from Model A's frozen
    final_logits only (failsense_v2.compute_baseline_logit). No gradient
    flows through it.
  - residual_network: IDENTICAL branch shapes to FailSense V1 (3 branches
    -> fusion -> output), with its output layer ZERO-INITIALIZED, so a
    freshly constructed model reproduces the MCP-based failure score
    (1-MCP) exactly before any training step.

HYPERPARAMETERS AND CHECKPOINT-SELECTION CRITERION -- IDENTICAL TO V1,
predeclared here before any training call, per instructions:
  - Input: the same 148 features (112 standardized representation + 30
    raw probability + 6 raw disagreement), built by failsense_v1's
    (reused, unchanged) feature pipeline. Standardization stats fit on
    TRAINING data only, saved with the checkpoint.
  - Target: failure_label (1 = Model A incorrect, 0 = correct) directly.
  - Loss: BCEWithLogitsLoss, unweighted.
  - Optimizer: AdamW, lr=1e-3, weight_decay=1e-4.
  - Batch size: 256. Max epochs: 100. Patience: 15. Seed: 42. FP32.
  - Checkpoint-selection criterion: LOWEST validation AURC on the
    CORRUPTED-ONLY validation subset (severity>0), same as V1.
  - No gating, clipping, dropout, or additional regularization -- out of
    scope for this version, per instructions.
=====================================================================

NOTE (post-hoc review update, not a retrain): the zero-residual
verification call below was updated to compare directly against an
INDEPENDENTLY computed 1-MCP (failsense.baselines.mcp_score on the
original final_logits) rather than a value derived from this module's
own anchor formula -- see failsense_v2.verify_zero_residual_reproduces_mcp's
docstring. This script itself was NOT re-run as part of that update (doing
so would retrain the model); the existing checkpoint
(.runtime/checkpoints/failsense_v2_best.pt) and training history
(reports/failsense_v2_training_summary.json) are unchanged. "Epoch zero"
(the untrained, pure-MCP state) is never itself evaluated by the
checkpoint-selection loop below -- best_val_aurc starts at +inf and is
first compared only after epoch 1's gradient updates -- so best_epoch=1
should not be read as evidence that the untrained anchor competed in and
lost the selection.
"""
from __future__ import annotations

import datetime
import json
import sys

import _bootstrap  # noqa: F401

import numpy as np
import torch

from failsense import baselines, config, detector_cache, failsense_v1, failsense_v2, metrics, splits
from failsense.probes import load_checkpoint as load_probe_checkpoint

# ---- Predeclared hyperparameters (identical to FailSense V1) ----
MAX_EPOCHS = 100
PATIENCE = 15
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
SEED = 42


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_failsense_v2] device = {device}")
    print(f"[train_failsense_v2] Architecture: failure_logit = logit(1-MCP) + residual_network(features)")
    print(f"[train_failsense_v2] Predeclared hyperparameters (identical to V1): max_epochs={MAX_EPOCHS}, "
          f"patience={PATIENCE}, batch_size={BATCH_SIZE}, lr={LEARNING_RATE}, weight_decay={WEIGHT_DECAY}, "
          f"seed={SEED}, selection_criterion=lowest corrupted-validation AURC")

    # ---- Load existing caches (read-only reuse; no new extraction) ----
    train_cache = detector_cache.load_detector_cache("detector_train")
    val_cache = detector_cache.load_detector_cache("detector_val")
    split = splits.load_split()

    # ---- Split isolation re-check ----
    test_id_set = set(split.test_ids.tolist())
    assert test_id_set.isdisjoint(set(train_cache.image_ids.tolist()))
    assert test_id_set.isdisjoint(set(val_cache.image_ids.tolist()))
    print("[train_failsense_v2] Split isolation verified: no detector-test IDs in either cache.")

    # ---- Feature construction (reused, unchanged, from failsense_v1) ----
    repr_tr = failsense_v1.build_representation_features(train_cache)
    standardization = failsense_v1.fit_standardization(repr_tr)  # TRAIN stats only
    print(f"[train_failsense_v2] Standardization fit on {len(repr_tr)} training samples "
          f"(112-dim mean/std, saved with checkpoint) -- identical procedure to V1.")

    train_features = failsense_v1.build_all_features(train_cache, standardization)
    val_features = failsense_v1.build_all_features(val_cache, standardization)
    assert train_features.shape == (80_000, 148), f"Unexpected train feature shape: {train_features.shape}"
    assert val_features.shape == (12_000, 148), f"Unexpected val feature shape: {val_features.shape}"
    print(f"[train_failsense_v2] Feature shapes verified: train={train_features.shape}, val={val_features.shape}")

    # ---- MCP anchor (baseline logit), cross-checked against failsense.baselines ----
    train_baseline_logit = failsense_v2.compute_baseline_logit(train_cache)
    val_baseline_logit = failsense_v2.compute_baseline_logit(val_cache)
    mcp_crosscheck_train = baselines.mcp_score(train_cache.final_logits)
    mcp_crosscheck_val = baselines.mcp_score(val_cache.final_logits)
    mcp_v2_train = failsense_v2.mcp_from_final_logits(train_cache.final_logits)
    mcp_v2_val = failsense_v2.mcp_from_final_logits(val_cache.final_logits)
    max_mcp_diff = float(max(
        np.max(np.abs(mcp_crosscheck_train - mcp_v2_train)),
        np.max(np.abs(mcp_crosscheck_val - mcp_v2_val)),
    ))
    print(f"[train_failsense_v2] MCP formula cross-check vs failsense.baselines.mcp_score: "
          f"max_abs_diff={max_mcp_diff:.3e} (expected ~0)")
    assert max_mcp_diff < 1e-6, "FailSense V2's MCP computation disagrees with failsense.baselines.mcp_score!"
    assert np.all(np.isfinite(train_baseline_logit)) and np.all(np.isfinite(val_baseline_logit)), \
        "Non-finite baseline logit -- numerical-stability clamp failed!"
    print(f"[train_failsense_v2] Baseline logit (anchor) is finite for all {len(train_baseline_logit)} train "
          f"+ {len(val_baseline_logit)} val samples. "
          f"train range=[{train_baseline_logit.min():.3f}, {train_baseline_logit.max():.3f}], "
          f"val range=[{val_baseline_logit.min():.3f}, {val_baseline_logit.max():.3f}]")

    # ---- No-leakage confirmation (same as V1; baseline logit is also a pure function of final_logits) ----
    print("[train_failsense_v2] No-leakage check: feature builders and the MCP anchor read only pooled "
          "features + classifier logits; labels/failure_labels/corruption/severity are never read by them "
          "(by construction, verified by code inspection).")

    train_targets = train_cache.failure_labels.astype(np.float32)
    val_targets = val_cache.failure_labels.astype(np.float32)
    val_is_corrupted = val_cache.severities > 0
    print(f"[train_failsense_v2] Train failure rate: {train_targets.mean()*100:.2f}%, "
          f"Val failure rate: {val_targets.mean()*100:.2f}% "
          f"(clean n={int((~val_is_corrupted).sum())}, corrupted n={int(val_is_corrupted.sum())})")

    # ---- REQUIRED VERIFICATION (STRENGTHENED): a zero residual reproduces 1-MCP,  ----
    # ---- compared directly against an INDEPENDENTLY computed MCP from the      ----
    # ---- ORIGINAL final_logits (failsense.baselines.mcp_score), not a value    ----
    # ---- derived from this module's own anchor formula.                       ----
    # Done on a FRESH, never-trained model, BEFORE the real (seeded) training
    # model is constructed inside train_failsense_v2. The check does not
    # depend on the random seed: the output layer is unconditionally
    # zero-initialized, so residual_logit==0 for ANY input regardless of how
    # the earlier layers (never reached) happen to be initialized.
    zero_residual_check_train = failsense_v2.verify_zero_residual_reproduces_mcp(
        train_cache.final_logits, mcp_crosscheck_train, device
    )
    zero_residual_check_val = failsense_v2.verify_zero_residual_reproduces_mcp(
        val_cache.final_logits, mcp_crosscheck_val, device
    )
    print(f"[train_failsense_v2] Zero-residual verification (train, vs. independent 1-MCP): {zero_residual_check_train}")
    print(f"[train_failsense_v2] Zero-residual verification (val, vs. independent 1-MCP): {zero_residual_check_val}")
    assert zero_residual_check_train["passed"] and zero_residual_check_val["passed"], \
        "A freshly-constructed FailSenseV2 does NOT reproduce the independently-computed 1-MCP failure score!"

    # ---- Train ----
    model, result = failsense_v2.train_failsense_v2(
        train_features=train_features,
        train_targets=train_targets,
        train_baseline_logit=train_baseline_logit,
        val_features=val_features,
        val_targets=val_targets,
        val_baseline_logit=val_baseline_logit,
        val_is_corrupted=val_is_corrupted,
        device=device,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
        batch_size=BATCH_SIZE,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        seed=SEED,
    )
    print(f"[train_failsense_v2] Stopped at epoch {len(result.epochs)}/{result.max_epochs} "
          f"(early_stopped={result.early_stopped}), best_epoch={result.best_epoch}, "
          f"best_val_aurc_corrupted={result.best_val_aurc_corrupted:.6f}, "
          f"params={result.num_parameters}, train_time={result.train_wall_time_seconds:.2f}s")

    # ---- Parameter count verification (same expected counts as V1: architecture is identical) ----
    probe1 = load_probe_checkpoint("layer1", device=device)
    probe2 = load_probe_checkpoint("layer2", device=device)
    probe_params = sum(p.numel() for p in probe1.parameters()) + sum(p.numel() for p in probe2.parameters())
    total_with_probes = result.num_parameters + probe_params
    print(f"[train_failsense_v2] Parameter count check: FailSense V2 trainable={result.num_parameters} "
          f"(expected 6025, same as V1), + frozen probes={probe_params} (expected 500) = {total_with_probes} "
          f"(expected 6525)")
    assert result.num_parameters == 6025, f"Expected 6025 trainable params, got {result.num_parameters}"
    assert probe_params == 500, f"Expected 500 frozen probe params, got {probe_params}"

    # ---- Save checkpoint (includes standardization stats) ----
    ckpt_path = failsense_v2.save_checkpoint(
        model, standardization, extra={"best_epoch": result.best_epoch, "best_val_aurc_corrupted": result.best_val_aurc_corrupted}
    )
    result.checkpoint_path = str(ckpt_path)
    print(f"[train_failsense_v2] Saved checkpoint (incl. standardization stats) to {ckpt_path}")
    print(f"[train_failsense_v2] FailSense V1 checkpoint untouched: "
          f"{failsense_v1.CHECKPOINT_PATH} != {failsense_v2.CHECKPOINT_PATH}")

    # ---- Reload verification: bit-exact predictions ----
    reloaded_model, reloaded_stats = failsense_v2.load_checkpoint(device)
    assert np.array_equal(reloaded_stats.mean, standardization.mean)
    assert np.array_equal(reloaded_stats.std, standardization.std)
    with torch.no_grad():
        r_v, p_v, d_v = failsense_v1.split_features(val_features)
        r_t, p_t, d_t = (torch.from_numpy(x).float().to(device) for x in (r_v, p_v, d_v))
        b_t = torch.from_numpy(val_baseline_logit).float().to(device)
        original_probs = model.failure_probability(r_t, p_t, d_t, b_t).cpu().numpy()
        reloaded_probs = reloaded_model.failure_probability(r_t, p_t, d_t, b_t).cpu().numpy()
    max_diff = float(np.max(np.abs(original_probs - reloaded_probs)))
    print(f"[train_failsense_v2] Reload verification: max_abs_diff={max_diff:.3e}")
    assert max_diff < 1e-6, "Reloaded FailSense V2 does not reproduce the trained model's predictions!"

    frozen_ok = all(not p.requires_grad for p in reloaded_model.parameters())
    assert frozen_ok
    print(f"[train_failsense_v2] Reloaded checkpoint frozen: {frozen_ok}")

    report = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device": str(device),
        "architecture_description": "failure_logit = logit(1-MCP) + residual_network(features); "
                                      "residual_network has IDENTICAL branch shapes to FailSense V1, "
                                      "output layer zero-initialized.",
        "hyperparameters": {
            "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY, "seed": SEED,
            "optimizer": "AdamW", "loss": "BCEWithLogitsLoss (unweighted)",
            "checkpoint_selection_criterion": "lowest corrupted-validation AURC",
            "dropout": "none", "gating": "none", "clipping": "none", "precision": "FP32",
            "identical_to_v1": True,
        },
        "architecture": {
            "feature_dim": 148,
            "branches": "repr Linear(112,32)+ReLU | prob Linear(30,16)+ReLU | disagree Linear(6,8)+ReLU "
                        "-> concat(56) -> fusion Linear(56,32)+ReLU -> output Linear(32,1) [zero-initialized], "
                        "output = logit(1-MCP) + output_layer_result",
            "num_trainable_parameters": result.num_parameters,
            "num_frozen_probe_parameters": probe_params,
            "num_total_parameters_incl_frozen_probes": total_with_probes,
            "expected_trainable": 6025, "expected_total_with_probes": 6525,
            "trainable_matches_expected": result.num_parameters == 6025,
            "total_matches_expected": total_with_probes == 6525,
        },
        "mcp_anchor_verification": {
            "mcp_formula_crosscheck_max_abs_diff_vs_baselines_module": max_mcp_diff,
            "baseline_logit_finite": True,
            "train_baseline_logit_range": [float(train_baseline_logit.min()), float(train_baseline_logit.max())],
            "val_baseline_logit_range": [float(val_baseline_logit.min()), float(val_baseline_logit.max())],
        },
        "zero_residual_reproduces_mcp_verification": {
            "train_baseline_logits": zero_residual_check_train,
            "val_baseline_logits": zero_residual_check_val,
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
        "failsense_v1_untouched": {
            "v1_checkpoint_path": str(failsense_v1.CHECKPOINT_PATH),
            "v2_checkpoint_path": str(failsense_v2.CHECKPOINT_PATH),
            "paths_distinct": str(failsense_v1.CHECKPOINT_PATH) != str(failsense_v2.CHECKPOINT_PATH),
        },
    }
    out_path = config.REPORTS_DIR / "failsense_v2_training_summary.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[train_failsense_v2] Wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
