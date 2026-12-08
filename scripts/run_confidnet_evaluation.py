#!/usr/bin/env python
"""Evaluate ConfidNet against MCP, entropy, margin, and SDN confusion on
the SAME detector-validation subsets used for the baseline evaluation.

Does NOT modify failsense.baselines, failsense.evaluation, or
failsense.plotting -- those remain exactly as already reviewed/approved.
ConfidNet's scoring (predicted TCP as confidence, 1-TCP as failure score)
is computed directly via failsense.metrics (generic, orientation-free)
rather than by extending baselines.ORIENTATION, so the existing 4
baselines' code path is reused completely unchanged (and its results are
reproduced here as a cross-check, not recomputed differently).

Writes:
  - results/confidnet/confidnet_results.csv / .json
  - results/confidnet/plots/*.png
  - reports/confidnet_evaluation_summary.json
"""
from __future__ import annotations

import datetime
import json
import platform
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from failsense import baselines, config, confidnet, detector_cache, evaluation, metrics, splits
from failsense.data import get_cifar10_test_subset_loader
from failsense.model import load_model_a

RESULTS_DIR = config.PROJECT_ROOT / "results" / "confidnet"
PLOTS_DIR = RESULTS_DIR / "plots"

METHOD_LABELS = {"mcp": "MCP", "entropy": "Entropy", "margin": "Margin", "confusion": "SDN Confusion", "confidnet": "ConfidNet"}
METHOD_COLORS = {"mcp": "#1f77b4", "entropy": "#ff7f0e", "margin": "#2ca02c", "confusion": "#d62728", "confidnet": "#9467bd"}

HIGH_CONFIDENCE_THRESHOLD = 0.9  # predeclared: MCP >= 0.9 defines a "high-confidence" prediction


def evaluate_confidnet_subsets(severities: np.ndarray, failure_labels: np.ndarray, confidence: np.ndarray):
    """Mirrors evaluation.evaluate_subset's per-subset logic for ConfidNet,
    using failure_score=1-confidence directly (per instructions) via the
    generic, orientation-free failsense.metrics functions -- without
    touching failsense.evaluation or failsense.baselines at all.
    """
    results = []
    failure_score = confidnet.confidnet_failure_score(confidence)
    for subset_name in evaluation.SUBSET_NAMES:
        mask = evaluation.subset_mask(severities, subset_name)
        n = int(mask.sum())
        if n == 0:
            continue
        results.append({
            "subset_name": subset_name,
            "num_samples": n,
            "accuracy_percent": float(100.0 * (1.0 - np.mean(failure_labels[mask]))),
            "failure_rate_percent": float(100.0 * np.mean(failure_labels[mask])),
            "auroc": metrics.auroc(failure_score[mask], failure_labels[mask]),
            "auprc": metrics.auprc(failure_score[mask], failure_labels[mask]),
            "aurc": metrics.aurc(confidence[mask], failure_labels[mask]),
        })
    return results


def high_confidence_error_analysis(val_cache, raw_scores_all: dict) -> dict:
    """For each method, report how it ranks the HIGH-CONFIDENCE ERRORS
    (MCP >= HIGH_CONFIDENCE_THRESHOLD AND failure_label==1) relative to
    its own full-population confidence distribution. A method good at
    catching these should give them a LOW percentile (ranked among its
    least-confident predictions); MCP itself cannot distinguish them at
    all, by construction (it assigned them high confidence to begin with).
    """
    mcp_conf = raw_scores_all["mcp"]  # already a "confidence" score (higher=more confident)
    failure = val_cache.failure_labels.astype(bool)
    hce_mask = failure & (mcp_conf >= HIGH_CONFIDENCE_THRESHOLD)
    n_hce = int(hce_mask.sum())

    method_confidences = {
        "mcp": raw_scores_all["mcp"],
        "entropy": -raw_scores_all["entropy"],  # entropy is "uncertainty"; flip for a confidence-oriented percentile
        "margin": raw_scores_all["margin"],
        "confusion": -raw_scores_all["confusion"],
        "confidnet": raw_scores_all["confidnet"],
    }

    report = {
        "threshold_mcp": HIGH_CONFIDENCE_THRESHOLD,
        "num_high_confidence_errors": n_hce,
        "num_high_confidence_errors_as_percent_of_all_failures": (
            100.0 * n_hce / max(1, int(failure.sum()))
        ),
        "per_method": {},
    }
    for name, conf in method_confidences.items():
        if n_hce == 0:
            report["per_method"][name] = None
            continue
        # Percentile rank of each HCE sample within this method's full
        # confidence distribution (0=least confident, 100=most confident).
        ranks = np.searchsorted(np.sort(conf), conf[hce_mask], side="right") / len(conf) * 100.0
        # Miss rate: among the method's own top-95%-most-confident (i.e. the
        # 95% it would "accept" at a 95% coverage operating point), what
        # fraction of the HCE samples are still in that accepted set?
        threshold_95 = np.quantile(conf, 0.05)  # bottom 5% rejected -> top 95% accepted
        miss_rate_95 = float(100.0 * np.mean(conf[hce_mask] >= threshold_95))
        report["per_method"][name] = {
            "mean_percentile_among_own_distribution": float(np.mean(ranks)),
            "median_percentile_among_own_distribution": float(np.median(ranks)),
            "miss_rate_percent_at_95pct_coverage": miss_rate_95,
        }
    return report


def measure_cached_head_inference(model: confidnet.ConfidNet, features: np.ndarray, device: torch.device) -> float:
    X = torch.from_numpy(features).float().to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.time()
    with torch.no_grad():
        _ = model.predicted_tcp(X)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.time() - start


def measure_end_to_end_inference(model_a, confidnet_model, device: torch.device, image_ids, batch_size: int = 500) -> float:
    """Full pipeline: raw clean images -> Model A forward (frozen) -> GAP ->
    ConfidNet forward, timed together, for a direct comparison against the
    cached-head-only timing above.
    """
    from failsense.features import global_average_pool

    loader = get_cifar10_test_subset_loader(image_ids, batch_size=batch_size, download=False)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.time()
    with torch.no_grad():
        for images, _labels in loader:
            images = images.to(device=device, dtype=torch.float32)
            _final_logits, activations = model_a(images)
            pooled = global_average_pool(activations["layer3"])
            _ = confidnet_model.predicted_tcp(pooled)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.time() - start


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[run_confidnet_evaluation] device = {device}")

    # ---- Load + verify frozen ConfidNet ----
    cn_model = confidnet.load_checkpoint(device)
    assert all(not p.requires_grad for p in cn_model.parameters()), "ConfidNet must be frozen for evaluation"
    print(f"[run_confidnet_evaluation] ConfidNet loaded, frozen, {cn_model.num_parameters():,} parameters.")

    # ---- Split isolation re-check ----
    split = splits.load_split()
    train_cache = detector_cache.load_detector_cache("detector_train")
    val_cache = detector_cache.load_detector_cache("detector_val")
    test_id_set = set(split.test_ids.tolist())
    assert test_id_set.isdisjoint(set(val_cache.image_ids.tolist()))
    assert test_id_set.isdisjoint(set(train_cache.image_ids.tolist()))
    print("[run_confidnet_evaluation] Split isolation re-verified: no detector-test IDs in either cache.")

    # ---- Existing 4 baselines: UNCHANGED code path (baselines.py, evaluation.py untouched) ----
    confusion_norm = baselines.fit_confusion_normalization(
        train_cache.final_logits, [train_cache.probe1_logits, train_cache.probe2_logits]
    )
    raw_scores = baselines.compute_all_raw_scores(
        val_cache.final_logits, val_cache.probe1_logits, val_cache.probe2_logits, confusion_norm
    )
    baseline_subset_results = evaluation.evaluate_all_subsets(val_cache.severities, val_cache.failure_labels, raw_scores)

    # ---- ConfidNet: predicted TCP from CACHED layer3 features (cached-head execution) ----
    with torch.no_grad():
        X_val = torch.from_numpy(val_cache.pooled_layer3).float().to(device)
        confidnet_confidence = cn_model.predicted_tcp(X_val).cpu().numpy()
    raw_scores["confidnet"] = confidnet_confidence  # for shared plotting/HCE helpers below only
    confidnet_subset_results = evaluate_confidnet_subsets(val_cache.severities, val_cache.failure_labels, confidnet_confidence)

    # ---- Combine into one table ----
    rows = []
    for r in baseline_subset_results:
        for bname, m in r.baseline_metrics.items():
            rows.append({"subset": r.subset_name, "method": bname, "num_samples": r.num_samples,
                         "accuracy_percent": r.accuracy_percent, "failure_rate_percent": r.failure_rate_percent,
                         "auroc": m["auroc"], "auprc": m["auprc"], "aurc": m["aurc"]})
    for r in confidnet_subset_results:
        rows.append({"subset": r["subset_name"], "method": "confidnet", "num_samples": r["num_samples"],
                     "accuracy_percent": r["accuracy_percent"], "failure_rate_percent": r["failure_rate_percent"],
                     "auroc": r["auroc"], "auprc": r["auprc"], "aurc": r["aurc"]})
    df = pd.DataFrame(rows)
    csv_path = RESULTS_DIR / "confidnet_results.csv"
    df.to_csv(csv_path, index=False)
    json_path = RESULTS_DIR / "confidnet_results.json"
    json_path.write_text(json.dumps(rows, indent=2))
    print(f"[run_confidnet_evaluation] Wrote {csv_path} and {json_path}")

    # ---- High-confidence-error analysis ----
    hce_report = high_confidence_error_analysis(val_cache, raw_scores)
    print(f"[run_confidnet_evaluation] High-confidence errors (MCP>={HIGH_CONFIDENCE_THRESHOLD}): "
          f"{hce_report['num_high_confidence_errors']} samples "
          f"({hce_report['num_high_confidence_errors_as_percent_of_all_failures']:.1f}% of all failures)")

    # ---- Plots (self-contained; does not touch failsense.plotting) ----
    def to_failure_score_generic(name, raw):
        return -raw if name in ("mcp", "margin", "confidnet") else raw

    def to_confidence_generic(name, raw):
        return raw if name in ("mcp", "margin", "confidnet") else -raw

    for subset_name in ("clean", "corrupted_all"):
        mask = evaluation.subset_mask(val_cache.severities, subset_name)
        fail = val_cache.failure_labels[mask]

        fig, ax = plt.subplots(figsize=(6, 5.5))
        for name in ("mcp", "entropy", "margin", "confusion", "confidnet"):
            fscore = to_failure_score_generic(name, raw_scores[name][mask])
            fpr, tpr, _ = metrics.roc_curve_points(fscore, fail)
            auc = metrics.auroc(fscore, fail)
            ax.plot(fpr, tpr, label=f"{METHOD_LABELS[name]} (AUROC={auc:.3f})", color=METHOD_COLORS[name])
        ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
        ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC (failure=positive) -- {subset_name}"); ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout(); fig.savefig(PLOTS_DIR / f"roc_{subset_name}.png", dpi=150); plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 5.5))
        for name in ("mcp", "entropy", "margin", "confusion", "confidnet"):
            fscore = to_failure_score_generic(name, raw_scores[name][mask])
            precision, recall, _ = metrics.pr_curve_points(fscore, fail)
            ap = metrics.auprc(fscore, fail)
            ax.plot(recall, precision, label=f"{METHOD_LABELS[name]} (AUPRC={ap:.3f})", color=METHOD_COLORS[name])
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
        ax.set_title(f"Precision-Recall (failure=positive) -- {subset_name}"); ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout(); fig.savefig(PLOTS_DIR / f"pr_{subset_name}.png", dpi=150); plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 5.5))
        for name in ("mcp", "entropy", "margin", "confusion", "confidnet"):
            conf = to_confidence_generic(name, raw_scores[name][mask])
            coverage, risk = metrics.risk_coverage_curve(conf, fail)
            area = metrics.aurc(conf, fail)
            ax.plot(coverage, risk, label=f"{METHOD_LABELS[name]} (AURC={area:.4f})", color=METHOD_COLORS[name])
        ax.set_xlabel("Coverage"); ax.set_ylabel("Risk")
        ax.set_title(f"Risk-Coverage -- {subset_name}"); ax.legend(loc="upper left", fontsize=8)
        fig.tight_layout(); fig.savefig(PLOTS_DIR / f"risk_coverage_{subset_name}.png", dpi=150); plt.close(fig)

    # AUROC-by-subset comparison bar chart (all 5 methods, all 7 subsets)
    subset_order = [r.subset_name for r in baseline_subset_results]
    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.8 / 5
    x = np.arange(len(subset_order))
    all_results_by_subset = {r.subset_name: r.baseline_metrics for r in baseline_subset_results}
    for r in confidnet_subset_results:
        all_results_by_subset.setdefault(r["subset_name"], {})["confidnet"] = {"auroc": r["auroc"]}
    for i, name in enumerate(("mcp", "entropy", "margin", "confusion", "confidnet")):
        values = [all_results_by_subset[s][name]["auroc"] for s in subset_order]
        ax.bar(x + i * width, values, width=width, label=METHOD_LABELS[name], color=METHOD_COLORS[name])
    ax.set_xticks(x + width * 2); ax.set_xticklabels(subset_order, rotation=30, ha="right")
    ax.set_ylabel("AUROC"); ax.set_title("AUROC by subset -- all 5 methods incl. ConfidNet")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(PLOTS_DIR / "auroc_by_subset_all_methods.png", dpi=150)
    plt.close(fig)
    print(f"[run_confidnet_evaluation] Wrote plots to {PLOTS_DIR}")

    # ---- Computational costs: cached-head vs end-to-end ----
    cached_head_time = measure_cached_head_inference(cn_model, val_cache.pooled_layer3, device)

    model_a = load_model_a(device=device)
    end_to_end_time = measure_end_to_end_inference(model_a, cn_model, device, split.val_ids, batch_size=500)

    training_summary = json.loads((config.REPORTS_DIR / "confidnet_training_summary.json").read_text())

    summary = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hardware": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
        "architecture_and_training": training_summary["architecture"],
        "training_result": training_summary["training_result"],
        "hyperparameters": training_summary["hyperparameters"],
        "tcp_target_verification": training_summary["tcp_target_verification"],
        "reload_verification": training_summary["reload_verification"],
        "deviations_from_original_paper": training_summary["deviations_from_original_paper"],
        "computational_costs": {
            "training_wall_time_seconds": training_summary["training_result"]["train_wall_time_seconds"],
            "cached_head_inference_seconds_for_12000_val_samples": cached_head_time,
            "cached_head_inference_ms_per_sample": 1000.0 * cached_head_time / len(val_cache.pooled_layer3),
            "end_to_end_inference_seconds_for_2000_val_samples": end_to_end_time,
            "end_to_end_inference_ms_per_sample": 1000.0 * end_to_end_time / len(split.val_ids),
            "note": "Cached-head = ConfidNet forward pass only, from already-extracted 64-dim features "
                    "(what this evaluation uses). End-to-end = Model A's full frozen forward pass + GAP + "
                    "ConfidNet, from raw images, measured once here for comparison -- NOT what any other "
                    "part of this evaluation uses (everything else reuses the existing caches).",
        },
        "high_confidence_error_analysis": hce_report,
        "split_isolation_reverified": True,
        "results_files": {"csv": str(csv_path), "json": str(json_path), "plots_dir": str(PLOTS_DIR)},
        "methodological_limitations": [
            "ConfidNet's 508K parameters make it larger than Model A (272K) -- a consequence of the official "
            "repo's fixed 400-wide hidden layers applied to our much smaller 64-dim input, not a new design "
            "choice here.",
            "No stage-2 encoder fine-tuning (explicit instruction) -- this is the 'selfconfid_classic' "
            "variant in the official repo's own terminology, not the fine-tuned 'selfconfid_cloning' variant.",
            "High-confidence-error threshold (MCP>=0.9) is a predeclared, conventional choice, not tuned.",
            "ConfidNet was trained on the SAME detector-train pool (clean + 3 training-exposure corruptions) "
            "as the SDN confusion-score normalization -- comparisons across methods use consistent data, but "
            "ConfidNet has strictly more information (a trained, task-specific head) than the training-free "
            "MCP/entropy/margin baselines, which is expected and appropriate for a learned-baseline comparison.",
        ],
    }
    out_path = config.REPORTS_DIR / "confidnet_evaluation_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"[run_confidnet_evaluation] Wrote {out_path}")
    print("\n[run_confidnet_evaluation] Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
