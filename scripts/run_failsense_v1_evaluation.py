#!/usr/bin/env python
"""Evaluate FailSense V1 against MCP, entropy, margin, SDN confusion, and
ConfidNet on the SAME detector-validation subsets used throughout.

Does NOT modify failsense.baselines, failsense.evaluation, or
failsense.plotting -- reused exactly as already reviewed/approved for the
4 training-free baselines; ConfidNet and FailSense are scored directly
via failsense.metrics (generic, orientation-free), same pattern as the
ConfidNet evaluation stage.

Writes:
  - results/failsense/v1/failsense_results.csv / .json
  - results/failsense/v1/high_confidence_error_coverage_analysis.csv
  - results/failsense/v1/inference_timing_benchmark.json
  - results/failsense/v1/plots/*.png
  - reports/failsense_v1_evaluation_summary.json

NOTE (post-hoc reorganization): this script and its slurm wrapper were
renamed from run_failsense_evaluation.py / failsense-eval-v1.slurm, and
its output directory moved from results/failsense/ (flat) to
results/failsense/v1/, to keep V1 cleanly separated from V2 and from the
generalization diagnostics. The already-produced output files were moved
to the new location unchanged -- this script was NOT re-run as part of
that reorganization, so results/failsense/v1/*.csv|json|png are the
EXACT, bit-identical files originally produced, not a regenerated copy.
"""
from __future__ import annotations

import datetime
import json
import platform
import time
from pathlib import Path

import _bootstrap  # noqa: F401

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from failsense import baselines, config, confidnet, detector_cache, evaluation, failsense_v1, metrics, splits
from failsense.data import get_cifar10_test_subset_loader
from failsense.features import global_average_pool
from failsense.model import load_model_a
from failsense.probes import load_checkpoint as load_probe_checkpoint

RESULTS_DIR = config.PROJECT_ROOT / "results" / "failsense" / "v1"
PLOTS_DIR = RESULTS_DIR / "plots"

ALL_METHODS = ("mcp", "entropy", "margin", "confusion", "confidnet", "failsense")
METHOD_LABELS = {
    "mcp": "MCP", "entropy": "Entropy", "margin": "Margin", "confusion": "SDN Confusion",
    "confidnet": "ConfidNet", "failsense": "FailSense V1",
}
METHOD_COLORS = {
    "mcp": "#1f77b4", "entropy": "#ff7f0e", "margin": "#2ca02c", "confusion": "#d62728",
    "confidnet": "#9467bd", "failsense": "#17becf",
}
HIGH_CONFIDENCE_THRESHOLD = 0.9
COVERAGE_LEVELS = (0.80, 0.90, 0.95, 0.99)


def to_failure_score(name: str, raw: np.ndarray) -> np.ndarray:
    if name in ("mcp", "margin", "confidnet"):
        return -raw
    if name == "failsense":
        return raw  # already a failure probability, higher=more likely to fail
    return raw  # entropy, confusion: already uncertainty-oriented


def to_confidence(name: str, raw: np.ndarray) -> np.ndarray:
    if name in ("mcp", "margin", "confidnet"):
        return raw
    if name == "failsense":
        return 1.0 - raw
    return -raw


def evaluate_method_subsets(name: str, severities: np.ndarray, failure_labels: np.ndarray, raw: np.ndarray):
    results = []
    fscore = to_failure_score(name, raw)
    conf = to_confidence(name, raw)
    for subset_name in evaluation.SUBSET_NAMES:
        mask = evaluation.subset_mask(severities, subset_name)
        n = int(mask.sum())
        if n == 0:
            continue
        results.append({
            "subset_name": subset_name, "num_samples": n,
            "accuracy_percent": float(100.0 * (1.0 - np.mean(failure_labels[mask]))),
            "failure_rate_percent": float(100.0 * np.mean(failure_labels[mask])),
            "auroc": metrics.auroc(fscore[mask], failure_labels[mask]),
            "auprc": metrics.auprc(fscore[mask], failure_labels[mask]),
            "aurc": metrics.aurc(conf[mask], failure_labels[mask]),
        })
    return results


def accepted_mask_at_coverage(confidence: np.ndarray, coverage: float):
    n = len(confidence)
    order = np.argsort(-confidence, kind="mergesort")
    n_accept = int(round(coverage * n))
    mask = np.zeros(n, dtype=bool)
    mask[order[:n_accept]] = True
    return mask, n_accept, n - n_accept


def multi_coverage_hce_analysis(val_cache, raw_scores_all: dict) -> dict:
    mcp_conf = raw_scores_all["mcp"]
    failure = val_cache.failure_labels.astype(bool)
    hce_mask = failure & (mcp_conf >= HIGH_CONFIDENCE_THRESHOLD)
    n_hce = int(hce_mask.sum())
    n_total = len(failure)

    method_confidences = {name: to_confidence(name, raw_scores_all[name]) for name in ALL_METHODS}

    rows = []
    for name, conf in method_confidences.items():
        for c in COVERAGE_LEVELS:
            mask, n_acc, n_rej = accepted_mask_at_coverage(conf, c)
            hce_rejected = int(np.sum(hce_mask & ~mask))
            hce_accepted = int(np.sum(hce_mask & mask))
            detection_rate = 100.0 * hce_rejected / n_hce if n_hce > 0 else None
            random_rate = 100.0 * (1.0 - c)
            rows.append({
                "method": name, "coverage": c, "n_total": n_total, "n_accepted": n_acc, "n_rejected": n_rej,
                "n_high_confidence_errors": n_hce, "hce_rejected_count": hce_rejected,
                "hce_accepted_count_missed": hce_accepted, "hce_detection_rate_percent": detection_rate,
                "random_rejection_expected_detection_rate_percent": random_rate,
                "detection_rate_minus_random_baseline_pp": (
                    (detection_rate - random_rate) if detection_rate is not None else None
                ),
            })

    clean_mask = val_cache.severities == 0
    return {
        "threshold_mcp": HIGH_CONFIDENCE_THRESHOLD,
        "num_high_confidence_errors": n_hce,
        "num_high_confidence_errors_as_percent_of_all_failures": 100.0 * n_hce / max(1, int(failure.sum())),
        "hce_composition": {"clean": int(np.sum(hce_mask & clean_mask)), "corrupted": int(np.sum(hce_mask & ~clean_mask))},
        "random_baseline_note": (
            "Theoretical random-rejection reference: expected detection rate = (1-coverage)*100%, i.e. "
            "20%/10%/5%/1% at coverage 80%/90%/95%/99%. A method must be compared against THIS, not merely "
            "against other methods, to establish effective HCE detection."
        ),
        "rows": rows,
    }


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[run_failsense_v1_evaluation] device = {device}")

    # ---- Load all frozen artifacts ----
    fs_model, fs_stats = failsense_v1.load_checkpoint(device)
    assert all(not p.requires_grad for p in fs_model.parameters())
    cn_model = confidnet.load_checkpoint(device)
    assert all(not p.requires_grad for p in cn_model.parameters())
    print(f"[run_failsense_v1_evaluation] FailSense V1 loaded, frozen, {fs_model.num_parameters()} parameters.")

    split = splits.load_split()
    train_cache = detector_cache.load_detector_cache("detector_train")
    val_cache = detector_cache.load_detector_cache("detector_val")
    test_id_set = set(split.test_ids.tolist())
    assert test_id_set.isdisjoint(set(val_cache.image_ids.tolist()))
    assert test_id_set.isdisjoint(set(train_cache.image_ids.tolist()))
    print("[run_failsense_v1_evaluation] Split isolation re-verified.")

    # ---- 4 existing baselines: UNCHANGED code path ----
    confusion_norm = baselines.fit_confusion_normalization(
        train_cache.final_logits, [train_cache.probe1_logits, train_cache.probe2_logits]
    )
    raw_scores = baselines.compute_all_raw_scores(
        val_cache.final_logits, val_cache.probe1_logits, val_cache.probe2_logits, confusion_norm
    )
    baseline_subset_results = evaluation.evaluate_all_subsets(val_cache.severities, val_cache.failure_labels, raw_scores)

    # ---- ConfidNet ----
    with torch.no_grad():
        X_val = torch.from_numpy(val_cache.pooled_layer3).float().to(device)
        raw_scores["confidnet"] = cn_model.predicted_tcp(X_val).cpu().numpy()

    # ---- FailSense V1 ----
    val_features = failsense_v1.build_all_features(val_cache, fs_stats)
    r_v, p_v, d_v = failsense_v1.split_features(val_features)
    with torch.no_grad():
        r_t, p_t, d_t = (torch.from_numpy(x).float().to(device) for x in (r_v, p_v, d_v))
        raw_scores["failsense"] = fs_model.failure_probability(r_t, p_t, d_t).cpu().numpy()

    # ---- Combine into one table (6 methods x 7 subsets) ----
    rows = []
    for r in baseline_subset_results:
        for bname, m in r.baseline_metrics.items():
            rows.append({"subset": r.subset_name, "method": bname, "num_samples": r.num_samples,
                         "accuracy_percent": r.accuracy_percent, "failure_rate_percent": r.failure_rate_percent,
                         "auroc": m["auroc"], "auprc": m["auprc"], "aurc": m["aurc"]})
    for name in ("confidnet", "failsense"):
        for r in evaluate_method_subsets(name, val_cache.severities, val_cache.failure_labels, raw_scores[name]):
            rows.append({"subset": r["subset_name"], "method": name, "num_samples": r["num_samples"],
                         "accuracy_percent": r["accuracy_percent"], "failure_rate_percent": r["failure_rate_percent"],
                         "auroc": r["auroc"], "auprc": r["auprc"], "aurc": r["aurc"]})
    df = pd.DataFrame(rows)
    csv_path = RESULTS_DIR / "failsense_results.csv"
    df.to_csv(csv_path, index=False)
    (RESULTS_DIR / "failsense_results.json").write_text(json.dumps(rows, indent=2))
    print(f"[run_failsense_v1_evaluation] Wrote {csv_path}")
    print(df.to_string(index=False))

    # ---- HCE analysis (multi-coverage, random baseline, all 6 methods) ----
    hce = multi_coverage_hce_analysis(val_cache, raw_scores)
    hce_df = pd.DataFrame(hce["rows"])
    hce_csv = RESULTS_DIR / "high_confidence_error_coverage_analysis.csv"
    hce_df.to_csv(hce_csv, index=False)
    print(f"[run_failsense_v1_evaluation] Wrote {hce_csv}")
    print(hce_df.to_string(index=False))

    # ---- Plots ----
    for subset_name in ("clean", "corrupted_all"):
        mask = evaluation.subset_mask(val_cache.severities, subset_name)
        fail = val_cache.failure_labels[mask]

        fig, ax = plt.subplots(figsize=(6.5, 6))
        for name in ALL_METHODS:
            fscore = to_failure_score(name, raw_scores[name][mask])
            fpr, tpr, _ = metrics.roc_curve_points(fscore, fail)
            auc = metrics.auroc(fscore, fail)
            ax.plot(fpr, tpr, label=f"{METHOD_LABELS[name]} (AUROC={auc:.3f})", color=METHOD_COLORS[name])
        ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
        ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC (failure=positive) -- {subset_name}"); ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout(); fig.savefig(PLOTS_DIR / f"roc_{subset_name}.png", dpi=150); plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.5, 6))
        for name in ALL_METHODS:
            fscore = to_failure_score(name, raw_scores[name][mask])
            precision, recall, _ = metrics.pr_curve_points(fscore, fail)
            ap = metrics.auprc(fscore, fail)
            ax.plot(recall, precision, label=f"{METHOD_LABELS[name]} (AUPRC={ap:.3f})", color=METHOD_COLORS[name])
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
        ax.set_title(f"Precision-Recall (failure=positive) -- {subset_name}"); ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout(); fig.savefig(PLOTS_DIR / f"pr_{subset_name}.png", dpi=150); plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.5, 6))
        for name in ALL_METHODS:
            conf = to_confidence(name, raw_scores[name][mask])
            coverage, risk = metrics.risk_coverage_curve(conf, fail)
            area = metrics.aurc(conf, fail)
            ax.plot(coverage, risk, label=f"{METHOD_LABELS[name]} (AURC={area:.4f})", color=METHOD_COLORS[name])
        ax.set_xlabel("Coverage"); ax.set_ylabel("Risk")
        ax.set_title(f"Risk-Coverage -- {subset_name}"); ax.legend(loc="upper left", fontsize=8)
        fig.tight_layout(); fig.savefig(PLOTS_DIR / f"risk_coverage_{subset_name}.png", dpi=150); plt.close(fig)

    subset_order = [r.subset_name for r in baseline_subset_results]
    all_results_by_subset = {r.subset_name: dict(r.baseline_metrics) for r in baseline_subset_results}
    for name in ("confidnet", "failsense"):
        for r in evaluate_method_subsets(name, val_cache.severities, val_cache.failure_labels, raw_scores[name]):
            all_results_by_subset.setdefault(r["subset_name"], {})[name] = {"auroc": r["auroc"]}
    fig, ax = plt.subplots(figsize=(12, 5))
    width = 0.8 / len(ALL_METHODS)
    x = np.arange(len(subset_order))
    for i, name in enumerate(ALL_METHODS):
        values = [all_results_by_subset[s][name]["auroc"] for s in subset_order]
        ax.bar(x + i * width, values, width=width, label=METHOD_LABELS[name], color=METHOD_COLORS[name])
    ax.set_xticks(x + width * (len(ALL_METHODS) - 1) / 2); ax.set_xticklabels(subset_order, rotation=30, ha="right")
    ax.set_ylabel("AUROC"); ax.set_title("AUROC by subset -- all 6 methods")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(PLOTS_DIR / "auroc_by_subset_all_methods.png", dpi=150)
    plt.close(fig)
    print(f"[run_failsense_v1_evaluation] Wrote plots to {PLOTS_DIR}")

    # ---- Measured (not claimed) inference cost: proper warmup/sync/repeats ----
    def time_cached_head(repeats=20, warmup=5):
        def run_once():
            with torch.no_grad():
                _ = fs_model.failure_probability(r_t, p_t, d_t)
        for _ in range(warmup):
            run_once()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(repeats):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            run_once()
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        return times

    times_cached = time_cached_head()
    arr = np.array(times_cached)
    cached_summary = {
        "repeats": len(arr), "num_samples": len(r_t), "total_seconds_mean": float(arr.mean()),
        "total_seconds_std": float(arr.std()), "ms_per_sample_mean": float(1000 * arr.mean() / len(r_t)),
        "ms_per_sample_std": float(1000 * arr.std() / len(r_t)),
    }

    # End-to-end: Model A + both probes + FailSense, from raw images (measured, not assumed)
    model_a = load_model_a(device=device)
    probe1 = load_probe_checkpoint("layer1", device=device)
    probe2 = load_probe_checkpoint("layer2", device=device)
    loader = get_cifar10_test_subset_loader(split.val_ids, batch_size=500, download=False)
    batches = [images for images, _labels in loader]
    num_samples_e2e = sum(b.shape[0] for b in batches)

    def run_e2e_once():
        with torch.no_grad():
            for images in batches:
                images = images.to(device=device, dtype=torch.float32)
                final_logits, activations = model_a(images)
                l1 = global_average_pool(activations["layer1"])
                l2 = global_average_pool(activations["layer2"])
                l3 = global_average_pool(activations["layer3"])
                p1_logits = probe1(l1)
                p2_logits = probe2(l2)
                repr_np = np.concatenate([l1.cpu().numpy(), l2.cpu().numpy(), l3.cpu().numpy()], axis=1)
                repr_std = failsense_v1.apply_standardization(repr_np, fs_stats)
                p1s = torch.softmax(p1_logits, dim=1).cpu().numpy()
                p2s = torch.softmax(p2_logits, dim=1).cpu().numpy()
                pfs = torch.softmax(final_logits, dim=1).cpu().numpy()
                prob_np = np.concatenate([p1s, p2s, pfs], axis=1)
                dis_np = np.stack([
                    np.sum(np.abs(p1s - p2s), axis=1), np.sum(np.abs(p1s - pfs), axis=1), np.sum(np.abs(p2s - pfs), axis=1),
                    (p1s.argmax(1) == p2s.argmax(1)).astype(np.float32),
                    (p1s.argmax(1) == pfs.argmax(1)).astype(np.float32),
                    (p2s.argmax(1) == pfs.argmax(1)).astype(np.float32),
                ], axis=1)
                r_e2e = torch.from_numpy(repr_std).float().to(device)
                p_e2e = torch.from_numpy(prob_np.astype(np.float32)).float().to(device)
                d_e2e = torch.from_numpy(dis_np.astype(np.float32)).float().to(device)
                _ = fs_model.failure_probability(r_e2e, p_e2e, d_e2e)

    WARMUP, REPEATS = 5, 20
    for _ in range(WARMUP):
        run_e2e_once()
    if device.type == "cuda":
        torch.cuda.synchronize()
    e2e_times = []
    for _ in range(REPEATS):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        run_e2e_once()
        if device.type == "cuda":
            torch.cuda.synchronize()
        e2e_times.append(time.perf_counter() - t0)
    e2e_arr = np.array(e2e_times)
    e2e_summary = {
        "repeats": len(e2e_arr), "num_samples": num_samples_e2e, "total_seconds_mean": float(e2e_arr.mean()),
        "total_seconds_std": float(e2e_arr.std()), "ms_per_sample_mean": float(1000 * e2e_arr.mean() / num_samples_e2e),
        "ms_per_sample_std": float(1000 * e2e_arr.std() / num_samples_e2e),
    }

    timing_report = {
        "protocol": {"warmup": WARMUP, "repeats": REPEATS, "cuda_synchronize": device.type == "cuda",
                     "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        "cached_head_only": cached_summary,
        "end_to_end_model_a_plus_probes_plus_failsense": e2e_summary,
        "note": "Measured directly with warm-up + CUDA synchronization + repetitions, matching the protocol "
                "established in the ConfidNet round-2 correction. No speed claim is made relative to ConfidNet "
                "or the other baselines beyond what these numbers show -- FailSense's end-to-end path additionally "
                "requires running both probes (cheap linear layers), which ConfidNet's end-to-end path did not.",
    }
    (RESULTS_DIR / "inference_timing_benchmark.json").write_text(json.dumps(timing_report, indent=2))
    print(json.dumps(timing_report, indent=2))

    # ---- Final summary report ----
    training_summary = json.loads((config.REPORTS_DIR / "failsense_v1_training_summary.json").read_text())
    summary = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hardware": {"python_version": platform.python_version(), "torch_version": torch.__version__,
                     "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        "architecture": training_summary["architecture"],
        "hyperparameters": training_summary["hyperparameters"],
        "training_result": training_summary["training_result"],
        "feature_verification": training_summary["feature_verification"],
        "split_isolation": training_summary["split_isolation"],
        "reload_verification": training_summary["reload_verification"],
        "computational_costs": timing_report,
        "high_confidence_error_analysis": hce,
        "results_files": {"csv": str(csv_path), "hce_csv": str(hce_csv), "plots_dir": str(PLOTS_DIR)},
    }
    out_path = config.REPORTS_DIR / "failsense_v1_evaluation_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"[run_failsense_v1_evaluation] Wrote {out_path}")
    print("\n[run_failsense_v1_evaluation] Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
