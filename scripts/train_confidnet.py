#!/usr/bin/env python
"""Train ConfidNet on Model A's cached 64-dim penultimate (layer3) features.

Reuses the EXISTING detector_train (80,000) / detector_val (12,000)
caches -- no new feature extraction, no Model A forward pass needed here
at all (features are already cached). Model A is not even loaded by this
script.

=====================================================================
HYPERPARAMETERS AND CHECKPOINT-SELECTION CRITERION, PREDECLARED HERE
BEFORE ANY TRAINING CALL (per instructions):
  - Input: Model A's cached 64-dim pooled layer3 (penultimate) features
    ONLY. Never labels or failure labels.
  - Architecture: 5 Linear layers, 64 -> 400 -> 400 -> 400 -> 400 -> 1,
    ReLU between hidden layers, no final activation (raw logit) --
    verified against the official repo (see failsense/confidnet.py).
  - Target: TCP(x, y*) = softmax(Model A final logits)[y*].
  - Loss: plain (unweighted) MSE between sigmoid(ConfidNet(x)) and TCP
    -- matches the official CIFAR-10 config's weighting=1 (a no-op).
  - Optimizer: Adam, lr=1e-4, batch_size=128 -- the official CIFAR-10
    selfconfid config's exact values.
  - max_epochs=300, patience=20 (on validation MSE loss) -- NOT from the
    original paper (which trained a fixed 500 epochs with no early
    stopping); this is our own predeclared stopping rule, analogous to
    the one already used for the layer1/layer2 linear probes (100/10),
    widened somewhat for this deeper, slower-to-converge (lr=1e-4) head.
  - Checkpoint-selection criterion: lowest validation MSE loss across
    all epochs actually run (same rule as the probes).
  - Seed: 42 (matches every other stage of this project).
=====================================================================
"""
from __future__ import annotations

import datetime
import json
import sys

import _bootstrap  # noqa: F401

import numpy as np
import torch

from failsense import confidnet, config, detector_cache

# ---- Predeclared hyperparameters (see module docstring) ----
MAX_EPOCHS = 300
PATIENCE = 20
BATCH_SIZE = 128
LEARNING_RATE = 1e-4
SEED = 42
INPUT_FEATURE = "pooled_layer3"  # Model A's 64-dim penultimate representation


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_confidnet] device = {device}")
    print(f"[train_confidnet] Predeclared hyperparameters: max_epochs={MAX_EPOCHS}, patience={PATIENCE}, "
          f"batch_size={BATCH_SIZE}, lr={LEARNING_RATE}, seed={SEED}, input={INPUT_FEATURE}")

    train_cache = detector_cache.load_detector_cache("detector_train")
    val_cache = detector_cache.load_detector_cache("detector_val")

    train_features = getattr(train_cache, INPUT_FEATURE)
    val_features = getattr(val_cache, INPUT_FEATURE)
    assert train_features.shape[1] == 64, f"Expected 64-dim input, got {train_features.shape[1]}"
    assert val_features.shape[1] == 64

    # ---- TCP target computation + verification ----
    train_tcp = confidnet.compute_tcp_targets(train_cache.final_logits, train_cache.labels)
    val_tcp = confidnet.compute_tcp_targets(val_cache.final_logits, val_cache.labels)

    # Verify: TCP must be in (0, 1], TCP <= MCP always (true-class prob can
    # never exceed the max-class prob), and TCP == MCP exactly iff the
    # prediction is correct (true class IS the argmax).
    final_probs_train = np.exp(train_cache.final_logits - train_cache.final_logits.max(1, keepdims=True))
    final_probs_train /= final_probs_train.sum(1, keepdims=True)
    mcp_train = final_probs_train.max(1)
    assert np.all((train_tcp > 0) & (train_tcp <= 1.0 + 1e-6)), "TCP out of (0,1] range"
    assert np.all(train_tcp <= mcp_train + 1e-6), "TCP exceeds MCP somewhere (should never happen)"
    correct_mask = train_cache.failure_labels == 0
    assert np.allclose(train_tcp[correct_mask], mcp_train[correct_mask], atol=1e-5), (
        "TCP should equal MCP exactly for correctly-classified samples"
    )
    print(f"[train_confidnet] TCP target verification PASSED: TCP in (0,1], TCP<=MCP always, "
          f"TCP==MCP for all {correct_mask.sum()} correctly-classified training samples.")

    # ---- Explicit confirmation: labels/failure_labels are not network inputs ----
    print(f"[train_confidnet] Network input shape: {train_features.shape} (only {INPUT_FEATURE}, "
          f"no labels/failure_labels columns present).")

    # ---- Train ----
    model, result = confidnet.train_confidnet(
        train_features=train_features,
        train_tcp_targets=train_tcp,
        val_features=val_features,
        val_tcp_targets=val_tcp,
        device=device,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
        batch_size=BATCH_SIZE,
        lr=LEARNING_RATE,
        seed=SEED,
    )
    print(f"[train_confidnet] Stopped at epoch {len(result.epochs)}/{result.max_epochs} "
          f"(early_stopped={result.early_stopped}), best_epoch={result.best_epoch}, "
          f"best_val_loss={result.best_val_loss:.6f}, params={result.num_parameters}, "
          f"train_time={result.train_wall_time_seconds:.2f}s")

    ckpt_path = confidnet.save_checkpoint(model, result)
    result.checkpoint_path = str(ckpt_path)
    print(f"[train_confidnet] Saved checkpoint to {ckpt_path}")

    # ---- Reload verification: bit-exact predictions ----
    reloaded = confidnet.load_checkpoint(device)
    with torch.no_grad():
        X_val_t = torch.from_numpy(val_features).float().to(device)
        original_tcp = model.predicted_tcp(X_val_t).cpu().numpy()
        reloaded_tcp = reloaded.predicted_tcp(X_val_t).cpu().numpy()
    max_diff = float(np.max(np.abs(original_tcp - reloaded_tcp)))
    print(f"[train_confidnet] Reload verification: max_abs_diff={max_diff:.3e}")
    assert max_diff < 1e-6, "Reloaded ConfidNet does not reproduce the trained model's predictions!"

    # ---- Frozen-parameter check on the reloaded checkpoint ----
    frozen_ok = all(not p.requires_grad for p in reloaded.parameters())
    print(f"[train_confidnet] Reloaded checkpoint frozen: {frozen_ok}")
    assert frozen_ok

    # ---- Split isolation: this script never touched detector_test or raw images ----
    print("[train_confidnet] Split isolation: only cached detector_train/detector_val arrays were used; "
          "no detector_test IDs, no raw images, no Model A forward pass invoked by this script.")

    report = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device": str(device),
        "hyperparameters": {
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "seed": SEED,
            "input_feature": INPUT_FEATURE,
            "optimizer": "Adam",
            "loss": "MSE (unweighted) between sigmoid(ConfidNet(x)) and TCP",
        },
        "architecture": {
            "layers": "Linear(64,400) -> ReLU -> Linear(400,400) -> ReLU (x3) -> Linear(400,1)",
            "num_parameters": result.num_parameters,
            "num_parameters_vs_model_a": f"{result.num_parameters} vs Model A's 272,474 "
                                         f"({result.num_parameters / 272474:.2f}x larger)",
        },
        "training_result": {
            "epochs_run": len(result.epochs),
            "max_epochs": result.max_epochs,
            "patience": result.patience,
            "early_stopped": result.early_stopped,
            "best_epoch": result.best_epoch,
            "best_val_loss": result.best_val_loss,
            "train_wall_time_seconds": result.train_wall_time_seconds,
            "checkpoint_path": result.checkpoint_path,
        },
        "training_curve": [
            {"epoch": e.epoch, "train_loss": e.train_loss, "val_loss": e.val_loss, "is_best": e.is_best}
            for e in result.epochs
        ],
        "tcp_target_verification": {
            "tcp_in_valid_range": True,
            "tcp_never_exceeds_mcp": True,
            "tcp_equals_mcp_for_correct_predictions": True,
            "num_correct_samples_checked": int(correct_mask.sum()),
        },
        "reload_verification": {"max_abs_diff": max_diff, "passed": max_diff < 1e-6},
        "frozen_parameter_check": frozen_ok,
        "deviations_from_original_paper": [
            "No stage-2 fine-tuning / encoder duplication: Model A stays completely frozen throughout; "
            "ConfidNet trains as a standalone head on cached features (explicit instruction).",
            "max_epochs=300 with patience=20 (early stopping on val MSE), vs. the original paper's fixed "
            "500 epochs with no early stopping -- our own predeclared stopping rule.",
            "Hidden width (400) kept fixed per the official repo's own convention across backbones, despite "
            "our 64-dim input being much smaller than VGG16's 512-dim -- this makes ConfidNet "
            f"({result.num_parameters:,} params) larger than Model A itself (272,474 params).",
        ],
    }
    out_path = config.REPORTS_DIR / "confidnet_training_summary.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[train_confidnet] Wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
