#!/usr/bin/env python
"""Diagnostic investigation of FailSense V1's (and ConfidNet's) validation
generalization problem. READ-ONLY: reuses the existing frozen checkpoints
and caches (detector_train, detector_val, and the new diagnostic
seen-corruption cache). No retraining, no architecture/hyperparameter
changes, no ablations, no final-test access. Does NOT overwrite any
existing results file -- everything is written under
results/failsense/diagnostics/ and a new reports/ file.

Covers:
  1. Train-cache breakdown: all 6 methods, separately for clean and each
     of the 3 training-exposure corruption types (gaussian_blur, saturate,
     spatter), aggregated across severities.
  2. (cache construction is a separate script: build_diagnostic_seen_corruption_cache.py)
  3. Seen-corruption (diagnostic cache, same val image IDs) vs. the
     EXISTING unseen-corruption (val cache, speckle_noise) comparison.
  4. Feature-distribution-shift analysis: standardized representation
     stats, probe accuracy, and disagreement patterns (correct vs.
     incorrect), across train/val/diagnostic subsets.
  5. CSV row-count verification (42 unique method/subset rows) -- done
     inline here as well as already confirmed separately.
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path

import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd
import torch

from failsense import baselines, config, confidnet, corruptions, detector_cache, failsense_v1, metrics, splits

DIAG_DIR = config.PROJECT_ROOT / "results" / "failsense" / "diagnostics"
ALL_METHODS = ("mcp", "entropy", "margin", "confusion", "confidnet", "failsense")


def to_failure_score(name: str, raw: np.ndarray) -> np.ndarray:
    if name in ("mcp", "margin", "confidnet"):
        return -raw
    return raw  # entropy, confusion, failsense: already failure/uncertainty-oriented


def to_confidence(name: str, raw: np.ndarray) -> np.ndarray:
    if name in ("mcp", "margin", "confidnet"):
        return raw
    if name == "failsense":
        return 1.0 - raw
    return -raw


def compute_method_scores(cache, confusion_norm, cn_model, fs_model, fs_stats, device) -> dict:
    """All 6 methods' raw scores for every record in `cache`."""
    raw = baselines.compute_all_raw_scores(cache.final_logits, cache.probe1_logits, cache.probe2_logits, confusion_norm)
    with torch.no_grad():
        X3 = torch.from_numpy(cache.pooled_layer3).float().to(device)
        raw["confidnet"] = cn_model.predicted_tcp(X3).cpu().numpy()

        feats = failsense_v1.build_all_features(cache, fs_stats)
        r, p, d = failsense_v1.split_features(feats)
        r_t, p_t, d_t = (torch.from_numpy(x).float().to(device) for x in (r, p, d))
        raw["failsense"] = fs_model.failure_probability(r_t, p_t, d_t).cpu().numpy()
    return raw


def evaluate_mask(raw_scores: dict, failure_labels: np.ndarray, mask: np.ndarray, subset_name: str) -> list:
    n = int(mask.sum())
    if n == 0:
        return []
    rows = []
    for name in ALL_METHODS:
        fscore = to_failure_score(name, raw_scores[name][mask])
        conf = to_confidence(name, raw_scores[name][mask])
        fail = failure_labels[mask]
        rows.append({
            "subset": subset_name, "method": name, "num_samples": n,
            "accuracy_percent": float(100.0 * (1.0 - np.mean(fail))),
            "failure_rate_percent": float(100.0 * np.mean(fail)),
            "auroc": metrics.auroc(fscore, fail), "auprc": metrics.auprc(fscore, fail), "aurc": metrics.aurc(conf, fail),
        })
    return rows


def corruption_mask(cache, name: str) -> np.ndarray:
    if name == "clean":
        return cache.severities == 0
    code = detector_cache.CORRUPTION_TO_CODE[name]
    return cache.corruption_codes == code


def feature_shift_summary(cache, mask, fs_stats) -> dict:
    """Standardized representation stats + probe accuracy + disagreement
    patterns (correct vs incorrect), for the subset `mask` of `cache`.
    """
    n = int(mask.sum())
    if n == 0:
        return {"n": 0}

    repr_raw = failsense_v1.build_representation_features(cache)[mask]
    repr_std = failsense_v1.apply_standardization(repr_raw, fs_stats)
    disagree = failsense_v1.build_disagreement_features(cache)[mask]

    labels = cache.labels[mask]
    failure = cache.failure_labels[mask].astype(bool)
    probe1_pred = np.argmax(cache.probe1_logits[mask], axis=1)
    probe2_pred = np.argmax(cache.probe2_logits[mask], axis=1)

    def disagree_stats(sub_mask):
        if sub_mask.sum() == 0:
            return None
        d = disagree[sub_mask]
        return {
            "l1_probe1_probe2_mean": float(d[:, 0].mean()), "l1_probe1_final_mean": float(d[:, 1].mean()),
            "l1_probe2_final_mean": float(d[:, 2].mean()), "agree_probe1_probe2_rate": float(d[:, 3].mean()),
            "agree_probe1_final_rate": float(d[:, 4].mean()), "agree_probe2_final_rate": float(d[:, 5].mean()),
        }

    return {
        "n": n,
        "standardized_representation": {
            "mean_abs_per_dim_mean": float(np.mean(np.abs(repr_std.mean(axis=0)))),
            "mean_per_dim_std": float(np.mean(repr_std.std(axis=0))),
            "max_abs_per_dim_mean": float(np.max(np.abs(repr_std.mean(axis=0)))),
            "max_per_dim_std": float(np.max(repr_std.std(axis=0))),
        },
        "probe_accuracy_percent": {
            "probe1": float(100.0 * np.mean(probe1_pred == labels)),
            "probe2": float(100.0 * np.mean(probe2_pred == labels)),
        },
        "disagreement_correct": disagree_stats(~failure),
        "disagreement_incorrect": disagree_stats(failure),
    }


def main() -> int:
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[investigate_generalization] device = {device}")

    # ---- Load everything read-only ----
    train_cache = detector_cache.load_detector_cache("detector_train")
    val_cache = detector_cache.load_detector_cache("detector_val")  # EXISTING, untouched
    diag_cache = detector_cache.load_detector_cache("diagnostic_seen_corruption_val")  # NEW
    split = splits.load_split()

    confusion_norm = baselines.fit_confusion_normalization(
        train_cache.final_logits, [train_cache.probe1_logits, train_cache.probe2_logits]
    )
    cn_model = confidnet.load_checkpoint(device)
    fs_model, fs_stats = failsense_v1.load_checkpoint(device)

    # ---- Item 5: re-verify the existing results CSV row count (read-only) ----
    existing_csv = pd.read_csv(config.PROJECT_ROOT / "results" / "failsense" / "failsense_results.csv")
    csv_check = {
        "total_rows": int(len(existing_csv)),
        "unique_method_subset_pairs": int(existing_csv[["method", "subset"]].drop_duplicates().shape[0]),
        "expected": 42, "passed": len(existing_csv) == 42 and existing_csv[["method", "subset"]].drop_duplicates().shape[0] == 42,
    }
    print(f"[investigate_generalization] CSV row-count check: {csv_check}")

    # ---- Item 1: train-cache breakdown (clean + each training corruption type) ----
    train_scores = compute_method_scores(train_cache, confusion_norm, cn_model, fs_model, fs_stats, device)
    train_rows = []
    for subset_name in ("clean",) + corruptions.EXTRA_TRAIN_CORRUPTIONS:
        mask = corruption_mask(train_cache, subset_name)
        train_rows.extend(evaluate_mask(train_scores, train_cache.failure_labels, mask, subset_name))
    train_df = pd.DataFrame(train_rows)
    train_csv_path = DIAG_DIR / "train_cache_breakdown.csv"
    train_df.to_csv(train_csv_path, index=False)
    print(f"[investigate_generalization] Wrote {train_csv_path}")
    print(train_df.to_string(index=False))

    # ---- Item 3: seen-corruption (diagnostic) vs. existing unseen-corruption (val) ----
    diag_scores = compute_method_scores(diag_cache, confusion_norm, cn_model, fs_model, fs_stats, device)
    val_scores = compute_method_scores(val_cache, confusion_norm, cn_model, fs_model, fs_stats, device)

    seen_rows = []
    seen_rows.extend(evaluate_mask(diag_scores, diag_cache.failure_labels, np.ones(len(diag_cache.failure_labels), dtype=bool), "seen_corruption_all"))
    for name in corruptions.EXTRA_TRAIN_CORRUPTIONS:
        mask = corruption_mask(diag_cache, name)
        seen_rows.extend(evaluate_mask(diag_scores, diag_cache.failure_labels, mask, f"seen_corruption_{name}"))
    # Existing (unseen-corruption) val results, recomputed here for an apples-to-apples comparison
    # using the SAME confusion_norm/checkpoints loaded in this script (not re-reading the old CSV).
    unseen_mask = val_cache.severities > 0
    seen_rows.extend(evaluate_mask(val_scores, val_cache.failure_labels, unseen_mask, "unseen_corruption_all_EXISTING_VAL"))

    comparison_df = pd.DataFrame(seen_rows)
    comparison_csv_path = DIAG_DIR / "seen_vs_unseen_corruption_comparison.csv"
    comparison_df.to_csv(comparison_csv_path, index=False)
    print(f"[investigate_generalization] Wrote {comparison_csv_path}")
    print(comparison_df.to_string(index=False))

    # ---- Item 4: feature-distribution-shift analysis ----
    shift_subsets = {
        "train_clean": (train_cache, corruption_mask(train_cache, "clean")),
        "train_gaussian_blur": (train_cache, corruption_mask(train_cache, "gaussian_blur")),
        "train_saturate": (train_cache, corruption_mask(train_cache, "saturate")),
        "train_spatter": (train_cache, corruption_mask(train_cache, "spatter")),
        "val_clean_EXISTING": (val_cache, val_cache.severities == 0),
        "val_corrupted_speckle_noise_EXISTING": (val_cache, val_cache.severities > 0),
        "diagnostic_gaussian_blur": (diag_cache, corruption_mask(diag_cache, "gaussian_blur")),
        "diagnostic_saturate": (diag_cache, corruption_mask(diag_cache, "saturate")),
        "diagnostic_spatter": (diag_cache, corruption_mask(diag_cache, "spatter")),
    }
    shift_report = {}
    for subset_name, (cache, mask) in shift_subsets.items():
        shift_report[subset_name] = feature_shift_summary(cache, mask, fs_stats)
    shift_path = DIAG_DIR / "feature_distribution_shift_analysis.json"
    shift_path.write_text(json.dumps(shift_report, indent=2))
    print(f"[investigate_generalization] Wrote {shift_path}")
    print(json.dumps(shift_report, indent=2))

    # ---- Consolidated summary ----
    summary = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "purpose": "Diagnostic-only investigation of FailSense V1 / ConfidNet generalization. No retraining, "
                   "no architecture changes, no ablations. Existing val cache/splits/results untouched.",
        "csv_row_count_verification": csv_check,
        "diagnostic_cache_info": {
            "pool_name": "diagnostic_seen_corruption_val", "num_records": int(diag_cache.num_records),
            "image_ids_source": "existing detector_val_ids (unchanged)",
            "corruptions": sorted(corruptions.EXTRA_TRAIN_CORRUPTIONS), "severities": [1, 2, 3, 4, 5],
            "does_not_overwrite": ["detector_val_cache.npz", "failsense_results.csv"],
        },
        "results_files": {
            "train_cache_breakdown_csv": str(train_csv_path),
            "seen_vs_unseen_comparison_csv": str(comparison_csv_path),
            "feature_distribution_shift_json": str(shift_path),
        },
    }
    summary_path = config.REPORTS_DIR / "failsense_generalization_diagnostic_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"[investigate_generalization] Wrote {summary_path}")
    print("\n[investigate_generalization] Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
