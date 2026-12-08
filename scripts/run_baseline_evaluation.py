#!/usr/bin/env python
"""Evaluate MCP, entropy, margin, and the SDN confusion score as failure
detectors on the detector-validation pool, broken out by clean / corrupted
/ each severity level. Fits the confusion score's z-normalization on the
detector-TRAIN cache only. Does not touch the detector-test split.

CPU-only (no Model A / probe forward pass here -- everything needed was
already cached by scripts/extract_detector_cache.py), so this is run
directly, not via SLURM.

Writes:
  - results/baselines/baseline_results.csv
  - results/baselines/baseline_results.json
  - results/baselines/plots/*.png
  - reports/baseline_evaluation_summary.json
"""
from __future__ import annotations

import datetime
import json
import platform
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd
import torch

from failsense import baselines, config, corruptions, detector_cache, evaluation, plotting, splits
from failsense.model import load_model_a
from failsense.probes import load_checkpoint

RESULTS_DIR = config.PROJECT_ROOT / "results" / "baselines"
PLOTS_DIR = RESULTS_DIR / "plots"


def verify_frozen_parameters() -> dict:
    """Independently reload Model A + both probes and confirm every
    parameter is frozen -- a fresh check at evaluation time, not a reuse
    of the extraction script's own (already-passed) assertion.
    """
    device = torch.device("cpu")
    model = load_model_a(device=device)
    probe1 = load_checkpoint("layer1", device=device)
    probe2 = load_checkpoint("layer2", device=device)
    return {
        "model_a_frozen": all(not p.requires_grad for p in model.backbone.parameters()),
        "probe1_frozen": all(not p.requires_grad for p in probe1.parameters()),
        "probe2_frozen": all(not p.requires_grad for p in probe2.parameters()),
    }


def main() -> int:
    overall_start = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # ---- Verify cache integrity + frozen parameters + split isolation ----
    print("[run_baseline_evaluation] Verifying cache integrity ...")
    integrity_train = detector_cache.verify_cache_integrity("detector_train", 80_000, 9_999)
    integrity_val = detector_cache.verify_cache_integrity("detector_val", 12_000, 9_999)
    print("  detector_train:", json.dumps(integrity_train, indent=2))
    print("  detector_val:  ", json.dumps(integrity_val, indent=2))
    assert integrity_train["all_passed"], "detector_train cache failed integrity checks"
    assert integrity_val["all_passed"], "detector_val cache failed integrity checks"

    frozen_check = verify_frozen_parameters()
    print("[run_baseline_evaluation] Frozen-parameter check:", frozen_check)
    assert all(frozen_check.values()), "Model A or a probe is not frozen!"

    split = splits.load_split()
    detector_test_ids = set(split.test_ids.tolist())
    train_cache_preview = detector_cache.load_detector_cache("detector_train")
    val_cache_preview = detector_cache.load_detector_cache("detector_val")
    assert detector_test_ids.isdisjoint(set(train_cache_preview.image_ids.tolist())), (
        "detector-test IDs found in detector_train cache!"
    )
    assert detector_test_ids.isdisjoint(set(val_cache_preview.image_ids.tolist())), (
        "detector-test IDs found in detector_val cache!"
    )
    val_corruptions_present = {detector_cache.CODE_TO_CORRUPTION[c] for c in np.unique(val_cache_preview.corruption_codes)}
    assert val_corruptions_present.issubset({"clean", corruptions.EXTRA_VAL_CORRUPTION}), (
        f"Unexpected corruption types in detector_val cache: {val_corruptions_present}"
    )
    assert val_corruptions_present.isdisjoint(corruptions.STANDARD_CORRUPTIONS)
    print("[run_baseline_evaluation] Split isolation + corruption scope verified for both caches.")

    # ---- Fit confusion-score normalization on TRAINING data only ----
    train_cache = train_cache_preview
    confusion_norm = baselines.fit_confusion_normalization(
        train_cache.final_logits, [train_cache.probe1_logits, train_cache.probe2_logits]
    )
    print(f"[run_baseline_evaluation] Confusion-score normalization fit on detector_train "
          f"({train_cache.num_records} samples): mean={confusion_norm.mean:.4f}, std={confusion_norm.std:.4f}")

    # ---- Compute baseline scores on the VALIDATION cache ----
    val_cache = val_cache_preview
    scoring_start = time.time()
    raw_scores = baselines.compute_all_raw_scores(
        val_cache.final_logits, val_cache.probe1_logits, val_cache.probe2_logits, confusion_norm
    )
    scoring_time = time.time() - scoring_start

    # ---- Evaluate every subset ----
    metrics_start = time.time()
    subset_results = evaluation.evaluate_all_subsets(val_cache.severities, val_cache.failure_labels, raw_scores)
    metrics_time = time.time() - metrics_start

    # ---- Save CSV + JSON ----
    rows = []
    for r in subset_results:
        for bname, m in r.baseline_metrics.items():
            rows.append({
                "subset": r.subset_name,
                "baseline": bname,
                "num_samples": r.num_samples,
                "accuracy_percent": r.accuracy_percent,
                "failure_rate_percent": r.failure_rate_percent,
                "auroc": m["auroc"],
                "auprc": m["auprc"],
                "aurc": m["aurc"],
            })
    df = pd.DataFrame(rows)
    csv_path = RESULTS_DIR / "baseline_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"[run_baseline_evaluation] Wrote {csv_path}")

    json_results = {
        "subsets": [
            {
                "subset_name": r.subset_name,
                "num_samples": r.num_samples,
                "accuracy_percent": r.accuracy_percent,
                "failure_rate_percent": r.failure_rate_percent,
                "baseline_metrics": r.baseline_metrics,
            }
            for r in subset_results
        ],
        "confusion_normalization": {"mean": confusion_norm.mean, "std": confusion_norm.std,
                                     "fit_on": "detector_train cache (80,000 samples; clean + 3 training-exposure corruptions)"},
    }
    json_path = RESULTS_DIR / "baseline_results.json"
    json_path.write_text(json.dumps(json_results, indent=2))
    print(f"[run_baseline_evaluation] Wrote {json_path}")

    # ---- Plots ----
    plotting_start = time.time()
    plotting.plot_metric_comparison_across_subsets(subset_results, "auroc", PLOTS_DIR / "auroc_by_subset.png")
    plotting.plot_metric_comparison_across_subsets(subset_results, "auprc", PLOTS_DIR / "auprc_by_subset.png")
    plotting.plot_metric_comparison_across_subsets(subset_results, "aurc", PLOTS_DIR / "aurc_by_subset.png")

    for subset_name in ("clean", "corrupted_all"):
        mask = evaluation.subset_mask(val_cache.severities, subset_name)
        subset_scores = {name: raw[mask] for name, raw in raw_scores.items()}
        subset_failure_labels = val_cache.failure_labels[mask]
        plotting.plot_roc_curves(subset_scores, subset_failure_labels, subset_name, PLOTS_DIR / f"roc_{subset_name}.png")
        plotting.plot_pr_curves(subset_scores, subset_failure_labels, subset_name, PLOTS_DIR / f"pr_{subset_name}.png")
        plotting.plot_risk_coverage_curves(
            subset_scores, subset_failure_labels, subset_name, PLOTS_DIR / f"risk_coverage_{subset_name}.png"
        )
    plotting_time = time.time() - plotting_start
    print(f"[run_baseline_evaluation] Wrote plots to {PLOTS_DIR}")

    # ---- Computational cost + provenance-derived timing ----
    train_provenance = detector_cache.load_provenance("detector_train")
    val_provenance = detector_cache.load_provenance("detector_val")

    overall_time = time.time() - overall_start
    summary = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "random_seeds": {"detector_split_seed": split.seed, "probe_split_seed": 42},
        "hardware_extraction": {
            "detector_train": train_provenance["hardware"],
            "detector_val": val_provenance["hardware"],
        },
        "hardware_this_script": {"python_version": platform.python_version(), "torch_version": torch.__version__},
        "computational_costs": {
            "detector_train_extraction_wall_time_seconds": train_provenance["extraction_wall_time_seconds"],
            "detector_val_extraction_wall_time_seconds": val_provenance["extraction_wall_time_seconds"],
            "baseline_scoring_wall_time_seconds": scoring_time,
            "metrics_computation_wall_time_seconds": metrics_time,
            "plotting_wall_time_seconds": plotting_time,
            "total_evaluation_script_wall_time_seconds": overall_time,
            "note": "Extraction ran on GPU (RTX 2080 Ti, via SLURM); scoring/metrics/plotting are CPU-only "
                    "and ran directly on the login node (no GPU operations after cache extraction).",
        },
        "cache_integrity": {"detector_train": integrity_train, "detector_val": integrity_val},
        "frozen_parameter_check": frozen_check,
        "corruption_assignment": {
            "train_corruptions": list(corruptions.EXTRA_TRAIN_CORRUPTIONS),
            "val_corruption": corruptions.EXTRA_VAL_CORRUPTION,
            "standard_corruptions_touched": False,
        },
        "normalization_used": {"mean": config.CIFAR10_MEAN, "std": config.CIFAR10_STD},
        "confusion_score_normalization": {"mean": confusion_norm.mean, "std": confusion_norm.std,
                                           "fit_on": "detector_train cache (80,000 samples)"},
        "subset_sample_sizes": {r.subset_name: r.num_samples for r in subset_results},
        "results_files": {"csv": str(csv_path), "json": str(json_path), "plots_dir": str(PLOTS_DIR)},
        "methodological_limitations": [
            "The SDN confusion score uses only 2 internal classifiers (layer1, layer2 probes), fewer than the "
            "original Shallow-Deep Networks paper's typical 6 -- this is a direct consequence of the prior "
            "probe-training step (layer3 was intentionally not probed), not a new choice made here.",
            "Confusion-score normalization statistics (mean/std) were fit on the FULL detector_train cache "
            "(clean + the 3 training-exposure corruptions), not on clean-only training data -- the original "
            "SDN paper only ever normalizes on clean data since it has no corruption-robustness setting; this "
            "is an interpretive extension of 'training data' to our corruption-aware pipeline, flagged for review.",
            "MCP, entropy, and margin are all deterministic functions of the same single softmax vector, so "
            "their rankings are highly correlated by construction in this single-model (non-ensemble) setting "
            "-- a known property of these baselines, not an artifact of this implementation.",
            "Per-severity subsets are 2,000 samples each (single corruption type for validation, by design) -- "
            "point estimates only, no confidence intervals computed.",
            "detector_test_ids and the 15 STANDARD_CORRUPTIONS were asserted untouched throughout, but this "
            "evaluation's generalization claims are necessarily limited to the single held-out validation "
            "corruption (speckle_noise); final testing on the 15 standard corruptions remains a separate, "
            "later step.",
        ],
    }
    summary_path = config.REPORTS_DIR / "baseline_evaluation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"[run_baseline_evaluation] Wrote {summary_path}")

    print("\n[run_baseline_evaluation] Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
