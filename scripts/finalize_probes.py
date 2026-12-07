#!/usr/bin/env python
"""Finalize the layer1/layer2 linear probes: early-stopped training (max 100
epochs, patience 10 on val loss), best-checkpoint saving, reload
verification, and comparison against the previous 30-epoch (no early
stopping) run.

Reuses the EXISTING cached features (.runtime/features/*.npz) and the
EXISTING probe split (reports/splits/probe_split_ids.json) unchanged --
no re-extraction, no re-splitting. Architectures are unchanged
(nn.Linear(16->10) and nn.Linear(32->10)).

Writes FailSense/reports/probes_final_summary.json.
"""
from __future__ import annotations

import datetime
import json
import sys

import _bootstrap  # noqa: F401

import numpy as np
import torch

from failsense import config, features, probes, splits

EXTRACTED_LAYERS = ("layer1", "layer2", "layer3")
PROBED_LAYERS = ("layer1", "layer2")
PREVIOUS_SUMMARY_PATH = config.REPORTS_DIR / "probes_summary.json"


def verify_cache_matches_existing_split() -> None:
    """Sanity check: the cached features' image_ids must exactly match the
    already-saved probe split -- we are REUSING, not recomputing, the split.
    """
    split = splits.load_probe_split()
    train_cache = features.load_extraction("probe_train", EXTRACTED_LAYERS)
    val_cache = features.load_extraction("probe_val", EXTRACTED_LAYERS)
    assert np.array_equal(np.sort(train_cache.image_ids), split.train_ids), (
        "Cached probe_train features do not match the saved probe split -- refusing to proceed."
    )
    assert np.array_equal(np.sort(val_cache.image_ids), split.val_ids), (
        "Cached probe_val features do not match the saved probe split -- refusing to proceed."
    )
    print("[finalize_probes] Cached features confirmed to match the existing (unchanged) probe split.")


def verify_reload_identical(layer_name: str, device: torch.device, val_features: np.ndarray) -> dict:
    """Load the just-trained probe's in-memory state vs. the freshly
    reloaded-from-disk checkpoint, and confirm bit-identical predictions
    (and logits) on the validation features.
    """
    reloaded = probes.load_checkpoint(layer_name, device=device)
    X_val = torch.from_numpy(val_features).float().to(device)
    with torch.no_grad():
        logits = reloaded(X_val)
    preds = logits.argmax(1).cpu().numpy()
    return {"reloaded_logits": logits.cpu().numpy(), "reloaded_preds": preds}


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[finalize_probes] device = {device}")

    verify_cache_matches_existing_split()

    train_cache = features.load_extraction("probe_train", EXTRACTED_LAYERS)
    val_cache = features.load_extraction("probe_val", EXTRACTED_LAYERS)

    previous_summary = None
    if PREVIOUS_SUMMARY_PATH.exists():
        previous_summary = json.loads(PREVIOUS_SUMMARY_PATH.read_text())
        print(f"[finalize_probes] Loaded previous (30-epoch) run summary from {PREVIOUS_SUMMARY_PATH}")

    probe_results = {}
    reload_checks = {}
    trained_probes = {}

    for layer in PROBED_LAYERS:
        print(f"\n[finalize_probes] Training {layer} probe: max_epochs=100, patience=10 (val loss) ...")
        probe, result = probes.train_probe(
            layer_name=layer,
            train_features=train_cache.features[layer],
            train_labels=train_cache.labels,
            val_features=val_cache.features[layer],
            val_labels=val_cache.labels,
            device=device,
            max_epochs=100,
            patience=10,
        )
        ckpt_path = probes.save_checkpoint(probe, layer, result)
        result.checkpoint_path = str(ckpt_path)
        probe_results[layer] = result
        trained_probes[layer] = probe
        print(
            f"[finalize_probes] {layer}: stopped at epoch {len(result.epochs)}/{result.max_epochs} "
            f"(early_stopped={result.early_stopped}), best_epoch={result.best_epoch}, "
            f"best_val_loss={result.best_val_loss:.4f}, best_val_acc={result.best_val_accuracy:.2f}%, "
            f"checkpoint={ckpt_path}"
        )

        # ---- Verify reload produces identical predictions ----
        with torch.no_grad():
            X_val = torch.from_numpy(val_cache.features[layer]).float().to(device)
            original_logits = probe(X_val).cpu().numpy()
            original_preds = original_logits.argmax(1)

        reload_result = verify_reload_identical(layer, device, val_cache.features[layer])
        preds_identical = bool(np.array_equal(original_preds, reload_result["reloaded_preds"]))
        max_logit_diff = float(np.max(np.abs(original_logits - reload_result["reloaded_logits"])))
        reload_checks[layer] = {
            "predictions_identical": preds_identical,
            "max_abs_logit_difference": max_logit_diff,
            "num_validation_samples_checked": int(len(original_preds)),
        }
        print(
            f"[finalize_probes] {layer} reload check: predictions_identical={preds_identical}, "
            f"max_abs_logit_diff={max_logit_diff:.3e}"
        )
        assert preds_identical, f"Reloaded {layer} probe produced different predictions than the trained one!"

    # ---- Comparison against the previous 30-epoch run ----
    comparison = {}
    if previous_summary is not None:
        for layer in PROBED_LAYERS:
            prev = previous_summary["probe_results"][layer]
            new = probe_results[layer]
            comparison[layer] = {
                "previous_30_epoch_run": {
                    "num_epochs": prev["num_epochs"],
                    "val_accuracy_percent": prev["val_accuracy_percent"],
                    "val_loss": prev["val_loss"],
                    "train_wall_time_seconds": prev["train_wall_time_seconds"],
                },
                "final_early_stopped_run": {
                    "epochs_run": len(new.epochs),
                    "max_epochs": new.max_epochs,
                    "patience": new.patience,
                    "early_stopped": new.early_stopped,
                    "best_epoch": new.best_epoch,
                    "val_accuracy_percent": new.best_val_accuracy,
                    "val_loss": new.best_val_loss,
                    "train_wall_time_seconds": new.train_wall_time_seconds,
                },
                "val_accuracy_change_percentage_points": new.best_val_accuracy - prev["val_accuracy_percent"],
                "val_loss_change": new.best_val_loss - prev["val_loss"],
            }

    report = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device": str(device),
        "reused_cached_features": True,
        "reused_existing_probe_split": True,
        "architecture_unchanged": True,
        "probe_results": {
            layer: {
                "architecture": f"nn.Linear(in_features={r.in_features}, out_features={config.NUM_CLASSES})",
                "num_parameters": r.num_parameters,
                "optimizer": "Adam(lr=1e-3)",
                "max_epochs": r.max_epochs,
                "patience": r.patience,
                "epochs_run": len(r.epochs),
                "early_stopped": r.early_stopped,
                "best_epoch": r.best_epoch,
                "best_val_accuracy_percent": r.best_val_accuracy,
                "best_val_loss": r.best_val_loss,
                "train_wall_time_seconds": r.train_wall_time_seconds,
                "checkpoint_path": r.checkpoint_path,
                "training_curve": [
                    {
                        "epoch": e.epoch,
                        "train_loss": e.train_loss,
                        "train_accuracy_percent": e.train_accuracy,
                        "val_loss": e.val_loss,
                        "val_accuracy_percent": e.val_accuracy,
                        "is_best": e.is_best,
                    }
                    for e in r.epochs
                ],
            }
            for layer, r in probe_results.items()
        },
        "reload_verification": reload_checks,
        "comparison_vs_previous_30_epoch_run": comparison,
        "data_accessed": "Cached CIFAR-10 TRAINING-set features only (probe_train + probe_val); "
        "no detector validation/test images, no CIFAR-10-C, touched by this run.",
    }

    out_path = config.REPORTS_DIR / "probes_final_summary.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[finalize_probes] Wrote report to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
