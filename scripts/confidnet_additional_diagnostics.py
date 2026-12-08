#!/usr/bin/env python
"""Additional ConfidNet diagnostics requested on review:
  1. Multi-coverage (80/90/95/99%) high-confidence-error analysis with
     EXACT accepted/rejected counts, verified coverage/threshold logic,
     computed separately per baseline (no assumption that entropy/margin
     behave like MCP).
  2. Properly warmed-up, CUDA-synchronized, multi-repetition timing
     benchmark: Model A alone vs. Model A + ConfidNet, same hardware,
     batch size, and sample set.

Read-only: reuses the existing trained ConfidNet checkpoint and the
existing detector caches. No retraining, no hyperparameter changes, no
changes to baselines/evaluation/plotting, no final-test access.

Writes:
  - results/confidnet/high_confidence_error_coverage_analysis.csv
  - results/confidnet/inference_timing_benchmark.json
  - Updates (merges into) reports/confidnet_evaluation_summary.json
"""
from __future__ import annotations

import datetime
import json
import platform
import time
from pathlib import Path

import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd
import torch

from failsense import baselines, config, confidnet, detector_cache, splits
from failsense.data import get_cifar10_test_subset_loader
from failsense.features import global_average_pool
from failsense.model import load_model_a

RESULTS_DIR = config.PROJECT_ROOT / "results" / "confidnet"
HIGH_CONFIDENCE_THRESHOLD = 0.9  # same predeclared threshold as the original HCE analysis
COVERAGE_LEVELS = (0.80, 0.90, 0.95, 0.99)


# --------------------------------------------------------------------------
# 1. Multi-coverage HCE analysis, with EXACT accepted/rejected counts.
# --------------------------------------------------------------------------
def accepted_mask_at_coverage(confidence: np.ndarray, coverage: float):
    """EXACT operational coverage: accept the top round(coverage*N) samples
    by rank (ties broken by stable sort, same convention as
    failsense.metrics' risk_coverage_curve). This differs, by design, from
    metrics.aurc's "distinct confidence value" grouping: that convention
    exists so the AURC *integral* is order-invariant across ties; here we
    want an exact, deployable integer accept/reject SPLIT at a fixed
    budget, which is a different (and for this question, more directly
    useful) notion of "coverage". Both are internally consistent; this
    function implements the "exact accepted count" interpretation
    explicitly, as requested.
    """
    n = len(confidence)
    order = np.argsort(-confidence, kind="mergesort")  # most confident first
    n_accept = int(round(coverage * n))
    mask = np.zeros(n, dtype=bool)
    mask[order[:n_accept]] = True
    return mask, n_accept, n - n_accept


def verify_coverage_implementation(confidence: np.ndarray) -> dict:
    """Self-check: accepted+rejected counts sum to N at every coverage
    level, accepted count matches round(coverage*N) exactly, and the
    accepted set's minimum confidence is >= the rejected set's maximum
    confidence (modulo exact ties at the cut boundary, reported).
    """
    n = len(confidence)
    checks = {}
    for c in COVERAGE_LEVELS:
        mask, n_acc, n_rej = accepted_mask_at_coverage(confidence, c)
        ok_sum = (n_acc + n_rej) == n
        ok_count = n_acc == int(round(c * n))
        min_accepted = float(confidence[mask].min()) if n_acc > 0 else None
        max_rejected = float(confidence[~mask].max()) if n_rej > 0 else None
        ok_ordering = (max_rejected is None or min_accepted is None) or (min_accepted >= max_rejected - 1e-9)
        checks[f"coverage_{c}"] = {
            "n_accept": n_acc, "n_reject": n_rej, "sum_matches_n": ok_sum,
            "count_matches_round(coverage*n)": ok_count, "accepted_min_confidence": min_accepted,
            "rejected_max_confidence": max_rejected, "ordering_consistent": bool(ok_ordering),
        }
    return checks


def multi_coverage_hce_analysis(val_cache, raw_scores_all: dict) -> dict:
    mcp_conf = raw_scores_all["mcp"]
    failure = val_cache.failure_labels.astype(bool)
    hce_mask = failure & (mcp_conf >= HIGH_CONFIDENCE_THRESHOLD)
    n_hce = int(hce_mask.sum())
    n_total = len(failure)

    method_confidences = {
        "mcp": raw_scores_all["mcp"],
        "entropy": -raw_scores_all["entropy"],
        "margin": raw_scores_all["margin"],
        "confusion": -raw_scores_all["confusion"],
        "confidnet": raw_scores_all["confidnet"],
    }

    # Verify the implementation itself once, using MCP's own distribution as the example.
    verification = verify_coverage_implementation(method_confidences["mcp"])

    rows = []
    for name, conf in method_confidences.items():
        for c in COVERAGE_LEVELS:
            mask, n_acc, n_rej = accepted_mask_at_coverage(conf, c)
            hce_rejected = int(np.sum(hce_mask & ~mask))   # HCE samples correctly flagged (rejected)
            hce_accepted = int(np.sum(hce_mask & mask))    # HCE samples that slipped through (accepted)
            detection_rate = 100.0 * hce_rejected / n_hce if n_hce > 0 else None
            rows.append({
                "method": name,
                "coverage": c,
                "n_total": n_total,
                "n_accepted": n_acc,
                "n_rejected": n_rej,
                "n_high_confidence_errors": n_hce,
                "hce_rejected_count": hce_rejected,
                "hce_accepted_count_missed": hce_accepted,
                "hce_detection_rate_percent": detection_rate,
                "hce_as_fraction_of_accepted_set_percent": (
                    100.0 * hce_accepted / n_acc if n_acc > 0 else None
                ),
            })

    # Where do the HCE samples come from (clean vs. corrupted)? Context only.
    clean_mask = val_cache.severities == 0
    hce_clean = int(np.sum(hce_mask & clean_mask))
    hce_corrupted = int(np.sum(hce_mask & ~clean_mask))

    return {
        "threshold_mcp": HIGH_CONFIDENCE_THRESHOLD,
        "num_high_confidence_errors": n_hce,
        "num_high_confidence_errors_as_percent_of_all_failures": 100.0 * n_hce / max(1, int(failure.sum())),
        "hce_composition": {"clean": hce_clean, "corrupted": hce_corrupted},
        "coverage_implementation_verification": verification,
        "coverage_definition": (
            "EXACT operational coverage: accept the top round(coverage*N) samples by each method's own "
            "confidence ranking (ties broken by stable sort). Differs by design from metrics.aurc's "
            "distinct-confidence-value grouping (used for order-invariant AURC integration); both are "
            "internally consistent, see accepted_mask_at_coverage()'s docstring."
        ),
        "rows": rows,
    }


# --------------------------------------------------------------------------
# 2. Properly warmed-up, synchronized, multi-repetition timing benchmark.
# --------------------------------------------------------------------------
def time_cached_head_only(cn_model, features: np.ndarray, device, warmup: int, repeats: int):
    X = torch.from_numpy(features).float().to(device)

    def run_once():
        with torch.no_grad():
            _ = cn_model.predicted_tcp(X)

    for _ in range(warmup):
        run_once()
    if device.type == "cuda":
        torch.cuda.synchronize()

    times = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        run_once()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return times


def time_model_a_alone(model_a, batches, device, warmup: int, repeats: int):
    def run_once():
        with torch.no_grad():
            for images in batches:
                _ = model_a(images.to(device=device, dtype=torch.float32))

    for _ in range(warmup):
        run_once()
    if device.type == "cuda":
        torch.cuda.synchronize()

    times = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        run_once()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return times


def time_model_a_plus_confidnet(model_a, cn_model, batches, device, warmup: int, repeats: int):
    def run_once():
        with torch.no_grad():
            for images in batches:
                _final_logits, activations = model_a(images.to(device=device, dtype=torch.float32))
                pooled = global_average_pool(activations["layer3"])
                _ = cn_model.predicted_tcp(pooled)

    for _ in range(warmup):
        run_once()
    if device.type == "cuda":
        torch.cuda.synchronize()

    times = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        run_once()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return times


def summarize_times(times, num_samples: int) -> dict:
    arr = np.array(times)
    return {
        "repeats": len(arr),
        "num_samples_per_repeat": num_samples,
        "total_seconds_mean": float(arr.mean()),
        "total_seconds_std": float(arr.std()),
        "total_seconds_min": float(arr.min()),
        "total_seconds_max": float(arr.max()),
        "ms_per_sample_mean": float(1000.0 * arr.mean() / num_samples),
        "ms_per_sample_std": float(1000.0 * arr.std() / num_samples),
    }


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[confidnet_additional_diagnostics] device = {device}")

    # ---- Load existing artifacts (read-only; no retraining) ----
    cn_model = confidnet.load_checkpoint(device)
    assert all(not p.requires_grad for p in cn_model.parameters())
    train_cache = detector_cache.load_detector_cache("detector_train")
    val_cache = detector_cache.load_detector_cache("detector_val")
    split = splits.load_split()

    confusion_norm = baselines.fit_confusion_normalization(
        train_cache.final_logits, [train_cache.probe1_logits, train_cache.probe2_logits]
    )
    raw_scores = baselines.compute_all_raw_scores(
        val_cache.final_logits, val_cache.probe1_logits, val_cache.probe2_logits, confusion_norm
    )
    with torch.no_grad():
        X_val = torch.from_numpy(val_cache.pooled_layer3).float().to(device)
        raw_scores["confidnet"] = cn_model.predicted_tcp(X_val).cpu().numpy()

    # ---- 1. Multi-coverage HCE analysis ----
    hce = multi_coverage_hce_analysis(val_cache, raw_scores)
    df = pd.DataFrame(hce["rows"])
    csv_path = RESULTS_DIR / "high_confidence_error_coverage_analysis.csv"
    df.to_csv(csv_path, index=False)
    print(f"[confidnet_additional_diagnostics] Wrote {csv_path}")
    print(df.to_string(index=False))

    # ---- 2. Timing benchmark: Model A alone vs. Model A + ConfidNet ----
    model_a = load_model_a(device=device)
    BATCH_SIZE = 500
    WARMUP = 5
    REPEATS = 20
    # split.val_ids is already the full, sorted 2,000-ID detector-validation
    # split; using it whole (rather than an arbitrary slice) keeps the
    # "raw images" path (loaded in this exact ID order) and the "cached
    # features" path (val_cache's first 2,000 rows = the clean block,
    # built from these same sorted IDs in the same order -- see
    # detector_pool.build_pool_records) representing IDENTICAL samples in
    # identical order, so all three timing configurations are directly
    # comparable.
    loader = get_cifar10_test_subset_loader(split.val_ids, batch_size=BATCH_SIZE, download=False)
    batches = [images for images, _labels in loader]  # fixed, identical sample set for both configurations
    num_samples = sum(b.shape[0] for b in batches)
    print(f"[confidnet_additional_diagnostics] Timing benchmark: batch_size={BATCH_SIZE}, "
          f"num_samples={num_samples}, warmup={WARMUP}, repeats={REPEATS}, device={device}, "
          f"gpu={torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu'}")

    times_a_alone = time_model_a_alone(model_a, batches, device, WARMUP, REPEATS)
    times_a_plus_cn = time_model_a_plus_confidnet(model_a, cn_model, batches, device, WARMUP, REPEATS)
    # Same 2,000 samples' CACHED layer3 features (the clean block = the
    # first len(split.val_ids) rows of val_cache, in the same sorted-ID
    # order -- see note above), same warmup/repeats protocol.
    cached_features_subset = val_cache.pooled_layer3[: len(split.val_ids)]
    times_cached_head = time_cached_head_only(cn_model, cached_features_subset, device, WARMUP, REPEATS)

    summary_a_alone = summarize_times(times_a_alone, num_samples)
    summary_a_plus_cn = summarize_times(times_a_plus_cn, num_samples)
    summary_cached_head = summarize_times(times_cached_head, num_samples)
    delta_ms_per_sample = summary_a_plus_cn["ms_per_sample_mean"] - summary_a_alone["ms_per_sample_mean"]

    timing_report = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hardware": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
        "protocol": {
            "batch_size": BATCH_SIZE, "num_samples": num_samples, "warmup_repeats": WARMUP,
            "timed_repeats": REPEATS, "cuda_synchronize": device.type == "cuda",
            "sample_set": "detector-validation IDs (first 2000), identical for both configurations",
        },
        "model_a_alone": summary_a_alone,
        "model_a_plus_confidnet": summary_a_plus_cn,
        "cached_head_only": summary_cached_head,
        "confidnet_marginal_overhead_ms_per_sample": delta_ms_per_sample,
        "confidnet_marginal_overhead_percent_of_model_a": (
            100.0 * delta_ms_per_sample / summary_a_alone["ms_per_sample_mean"]
        ),
        "note_on_prior_single_shot_measurement": (
            "The previous (round-1) end-to-end timing (9.6s / 2000 samples, 4.8ms/sample) was a single, "
            "un-warmed-up measurement in a fresh process and is superseded by this warmed-up, repeated, "
            "synchronized benchmark -- see model_a_alone / model_a_plus_confidnet above for the corrected "
            "steady-state figures."
        ),
    }
    timing_path = RESULTS_DIR / "inference_timing_benchmark.json"
    timing_path.write_text(json.dumps(timing_report, indent=2))
    print(f"[confidnet_additional_diagnostics] Wrote {timing_path}")
    print(json.dumps(timing_report, indent=2))

    # ---- Update (merge into) the existing evaluation summary ----
    summary_path = config.REPORTS_DIR / "confidnet_evaluation_summary.json"
    summary = json.loads(summary_path.read_text())
    summary["additional_diagnostics"] = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "requested_by": "review round 2",
        "multi_coverage_hce_analysis": hce,
        "timing_benchmark_proper": timing_report,
        "note": "These diagnostics are additive; no retraining occurred, no hyperparameters changed, "
                "the original ConfidNet checkpoint and existing caches were reused read-only.",
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"[confidnet_additional_diagnostics] Updated {summary_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
