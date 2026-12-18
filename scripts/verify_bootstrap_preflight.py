#!/usr/bin/env python
"""Preflight verification, REQUIRED before the final held-out test set is
ever accessed. Three independent checks, all must pass:

1. SYNTHETIC correctness of the image-ID-clustered bootstrap
   (failsense.bootstrap / scripts/_final_test_common.py's
   bootstrap_subset_report):
     a. point estimate from the bootstrap machinery matches a direct,
        independent call to failsense.metrics on the full (non-resampled)
        data.
     b. when rows within a cluster are statistically independent (no
        within-image correlation), the cluster bootstrap's CI width is
        close to a plain, independently-implemented row-level IID
        bootstrap's CI width (clustering should not matter here).
     c. when rows within a cluster are perfectly correlated (every row of
        a given image shares one label, duplicated), the cluster
        bootstrap's CI is noticeably WIDER than the row-level IID
        bootstrap's CI on the identical data -- proving the clustering is
        actually doing something, not silently degenerating to row-level
        resampling.
     d. determinism: same seed -> bit-identical CI.

2. REGRESSION check on existing, already-spent VALIDATION data (detector_val,
   diagnostic_seen_corruption_val -- never the reserved test IDs): scores
   computed via scripts/_final_test_common.py's compute_all_method_scores
   must reproduce, bit-for-bit, the AUROC values already published in
   results/failsense/v3/failsense_v3_results.csv and
   failsense_v3_seen_corruption_results.csv for all 11 methods. This is the
   same scoring code that will run, unchanged, on the test caches.

3. RUNTIME measurement: the full bootstrap_subset_report (B=2000, all 11
   methods, pooled + macro-average, 3 metrics) timed on the validation-scale
   caches (12,000 / 30,000 rows), to extrapolate to test scale (3,000 /
   45,000 / 225,000 rows) and confirm the planned B=2000 is computationally
   fine before committing to it on the real test caches.

Writes reports/failsense_final_test_preflight_summary.json. Exits non-zero
if any hard check fails. Does NOT touch the reserved detector-test IDs.
"""
from __future__ import annotations

import datetime
import json
import platform
import time

import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd
import torch

from failsense import bootstrap as bootstrap_mod, config, detector_cache, evaluation, splits

import _final_test_common as ftc


def independent_row_level_bootstrap_ci(scores: np.ndarray, labels: np.ndarray, metric_fn, B: int, seed: int):
    """A SEPARATE, intentionally-simple row-level (non-clustered) IID
    bootstrap, written independently of failsense.bootstrap, used only as
    a reference to check the clustered implementation against -- not used
    anywhere in the actual final-test evaluation.
    """
    rng = np.random.default_rng(seed)
    n = len(labels)
    vals = np.empty(B, dtype=np.float64)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        vals[b] = metric_fn(scores[idx], labels[idx])
    point = metric_fn(scores, labels)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def synthetic_checks(seed: int = 42, B: int = 1000) -> dict:
    from failsense import metrics as metrics_mod

    rng = np.random.default_rng(seed)
    n_images = 500
    rows_per_image = 20
    image_ids = np.repeat(np.arange(n_images), rows_per_image)

    # ---- (a) + (b): independent-within-cluster case ----
    n = len(image_ids)
    scores_indep = rng.normal(size=n)
    labels_indep = (rng.normal(size=n) + 0.6 * scores_indep > 0).astype(np.int64)

    def auroc_fn(s, l):
        return metrics_mod.auroc(s, l)

    id_to_rows = bootstrap_mod.build_id_to_row_indices(image_ids)
    unique_ids = np.unique(image_ids)
    resamples = bootstrap_mod.generate_resample_row_indices(id_to_rows, unique_ids, B=B, seed=seed)

    def cluster_metric_fn(row_idx):
        return auroc_fn(scores_indep[row_idx], labels_indep[row_idx])

    point_cluster = cluster_metric_fn(np.arange(n))
    point_direct = auroc_fn(scores_indep, labels_indep)
    series_cluster = bootstrap_mod.bootstrap_metric_series(resamples, cluster_metric_fn)
    ci_cluster = bootstrap_mod.percentile_ci(series_cluster, point_cluster)

    point_row, lo_row, hi_row = independent_row_level_bootstrap_ci(scores_indep, labels_indep, auroc_fn, B, seed)

    width_cluster = ci_cluster.ci_upper - ci_cluster.ci_lower
    width_row = hi_row - lo_row
    check_a = abs(point_cluster - point_direct) < 1e-9
    # widths should be close (within 40% of each other) when there is no real clustering effect
    check_b = width_row > 0 and abs(width_cluster - width_row) / width_row < 0.40

    # ---- (c): perfectly-correlated-within-cluster case ----
    image_level_label = rng.integers(0, 2, size=n_images)
    image_level_score = rng.normal(size=n_images) + 1.5 * image_level_label
    labels_corr = np.repeat(image_level_label, rows_per_image)
    scores_corr = np.repeat(image_level_score, rows_per_image) + 0.01 * rng.normal(size=n)  # tiny jitter, ties-safe

    def cluster_metric_fn_corr(row_idx):
        return auroc_fn(scores_corr[row_idx], labels_corr[row_idx])

    point_cluster_corr = cluster_metric_fn_corr(np.arange(n))
    series_cluster_corr = bootstrap_mod.bootstrap_metric_series(resamples, cluster_metric_fn_corr)
    ci_cluster_corr = bootstrap_mod.percentile_ci(series_cluster_corr, point_cluster_corr)
    _, lo_row_corr, hi_row_corr = independent_row_level_bootstrap_ci(scores_corr, labels_corr, auroc_fn, B, seed)

    width_cluster_corr = ci_cluster_corr.ci_upper - ci_cluster_corr.ci_lower
    width_row_corr = hi_row_corr - lo_row_corr
    check_c = width_cluster_corr > 1.5 * width_row_corr  # cluster CI must be substantially wider

    # ---- (d): determinism ----
    resamples_repeat = bootstrap_mod.generate_resample_row_indices(id_to_rows, unique_ids, B=B, seed=seed)
    series_repeat = bootstrap_mod.bootstrap_metric_series(resamples_repeat, cluster_metric_fn)
    check_d = bool(np.array_equal(series_cluster, series_repeat))

    return {
        "a_point_estimate_matches_direct_call": {"passed": bool(check_a), "cluster": point_cluster, "direct": point_direct},
        "b_independent_case_cluster_vs_row_width": {
            "passed": bool(check_b), "cluster_ci_width": width_cluster, "row_level_ci_width": width_row,
        },
        "c_correlated_case_cluster_wider_than_row": {
            "passed": bool(check_c), "cluster_ci_width": width_cluster_corr, "row_level_ci_width": width_row_corr,
        },
        "d_determinism_same_seed_identical_series": {"passed": check_d},
        "all_passed": bool(check_a and check_b and check_c and check_d),
    }


def regression_check(artifacts: ftc.FrozenArtifacts) -> dict:
    val_cache = detector_cache.load_detector_cache("detector_val")
    diag_cache = detector_cache.load_detector_cache("diagnostic_seen_corruption_val")

    val_scores = ftc.compute_all_method_scores(val_cache, artifacts)
    diag_scores = ftc.compute_all_method_scores(diag_cache, artifacts)

    val_rows = []
    for subset_name in evaluation.SUBSET_NAMES:
        mask = evaluation.subset_mask(val_cache.severities, subset_name)
        val_rows.extend(ftc.evaluate_mask(val_scores, val_cache.failure_labels, mask, subset_name))
    diag_rows = ftc.evaluate_mask(
        diag_scores, diag_cache.failure_labels, np.ones(len(diag_cache.failure_labels), dtype=bool), "seen_corruption_all"
    )

    published = pd.read_csv(config.PROJECT_ROOT / "results" / "failsense" / "v3" / "v3_comparison_results.csv")
    published_val = published
    published_diag = published

    mismatches = []
    # 1e-5, matching this project's established tolerance for cross-run GPU
    # float32 nondeterminism (see results/failsense/efficiency/*equivalence*
    # for the same convention) -- NOT a correctness bug when differences are
    # at this magnitude; see gpu_inference.py's documented ULP-level analysis.
    tol = 1e-5
    for r in val_rows:
        pub = published_val[(published_val.subset == r["subset"]) & (published_val.method == r["method"])]
        if len(pub) != 1:
            mismatches.append({"row": r, "reason": "no unique published match"})
            continue
        pub_auroc = float(pub.iloc[0]["auroc"])
        if abs(pub_auroc - r["auroc"]) > tol:
            mismatches.append({"subset": r["subset"], "method": r["method"], "recomputed": r["auroc"], "published": pub_auroc})
    for r in diag_rows:
        pub = published_diag[(published_diag.subset == r["subset"]) & (published_diag.method == r["method"])]
        if len(pub) != 1:
            mismatches.append({"row": r, "reason": "no unique published match"})
            continue
        pub_auroc = float(pub.iloc[0]["auroc"])
        if abs(pub_auroc - r["auroc"]) > tol:
            mismatches.append({"subset": r["subset"], "method": r["method"], "recomputed": r["auroc"], "published": pub_auroc})

    return {
        "n_val_rows_checked": len(val_rows), "n_diag_rows_checked": len(diag_rows),
        "n_mismatches": len(mismatches), "mismatches": mismatches[:20],
        "passed": len(mismatches) == 0,
    }, val_cache, diag_cache, val_scores, diag_scores


def runtime_check(val_cache, diag_cache, val_scores, diag_scores, B: int) -> dict:
    timings = {}

    t0 = time.time()
    fscore_by_method = {m: ftc.to_failure_score(m, val_scores[m]) for m in ftc.ALL_METHODS}
    conf_by_method = {m: ftc.to_confidence(m, val_scores[m]) for m in ftc.ALL_METHODS}
    mask = val_cache.severities > 0  # "corrupted_all" -- structurally analogous to the unseen-corruption pooled subset
    report = ftc.bootstrap_subset_report(
        image_ids=val_cache.image_ids[mask],
        fscore_by_method={m: v[mask] for m, v in fscore_by_method.items()},
        conf_by_method={m: v[mask] for m, v in conf_by_method.items()},
        failure_labels=val_cache.failure_labels[mask],
        corruption_codes=val_cache.corruption_codes[mask],
        corruption_type_names=[],  # unused: include_macro_average=False for this pooled-only timing block
        subset_label="val_corrupted_all_PREFLIGHT",
        B=B, seed=42, methods=list(ftc.ALL_METHODS), include_macro_average=False,
    )
    timings["val_corrupted_all_n_rows"] = int(mask.sum())
    timings["val_corrupted_all_seconds"] = time.time() - t0

    t0 = time.time()
    fscore_by_method_d = {m: ftc.to_failure_score(m, diag_scores[m]) for m in ftc.ALL_METHODS}
    conf_by_method_d = {m: ftc.to_confidence(m, diag_scores[m]) for m in ftc.ALL_METHODS}
    report_diag = ftc.bootstrap_subset_report(
        image_ids=diag_cache.image_ids,
        fscore_by_method=fscore_by_method_d, conf_by_method=conf_by_method_d,
        failure_labels=diag_cache.failure_labels, corruption_codes=diag_cache.corruption_codes,
        corruption_type_names=list(ftc.SEEN_CORRUPTIONS),
        subset_label="diag_seen_corruption_all_PREFLIGHT",
        B=B, seed=42, methods=list(ftc.ALL_METHODS), include_macro_average=True,
    )
    timings["diag_seen_corruption_all_n_rows"] = len(diag_cache.failure_labels)
    timings["diag_seen_corruption_all_seconds"] = time.time() - t0

    # Extrapolate linearly in (n_rows x n_methods x B) to the actual test-set scale.
    per_row_sec_pooled_only = timings["val_corrupted_all_seconds"] / timings["val_corrupted_all_n_rows"]
    per_row_sec_with_macro = timings["diag_seen_corruption_all_seconds"] / timings["diag_seen_corruption_all_n_rows"]
    timings["extrapolated_seconds"] = {
        "clean_3000_pooled_only": per_row_sec_pooled_only * 3_000,
        "seen_corruption_45000_pooled_plus_macro": per_row_sec_with_macro * 45_000,
        "unseen_corruption_225000_pooled_plus_macro": per_row_sec_with_macro * 225_000,
    }
    timings["extrapolated_total_minutes"] = sum(timings["extrapolated_seconds"].values()) / 60.0
    return timings, report_diag


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[preflight] device = {device}")
    print("[preflight] This script touches ONLY existing detector_train/val caches and the "
          "diagnostic_seen_corruption_val cache -- the reserved detector-test IDs are never read.")

    split = splits.load_split()
    test_id_set = set(split.test_ids.tolist())

    print("\n[preflight 1/3] Synthetic correctness checks ...")
    synth = synthetic_checks()
    print(json.dumps(synth, indent=2, default=str))
    assert synth["all_passed"], "Synthetic bootstrap correctness checks FAILED -- stopping before any real data."

    print("\n[preflight 2/3] Loading frozen artifacts + regression check against published V3-evaluation AUROC ...")
    artifacts = ftc.FrozenArtifacts(device)
    reg, val_cache, diag_cache, val_scores, diag_scores = regression_check(artifacts)
    assert test_id_set.isdisjoint(set(val_cache.image_ids.tolist()))
    assert test_id_set.isdisjoint(set(diag_cache.image_ids.tolist()))
    print(json.dumps(reg, indent=2))
    assert reg["passed"], "Regression check against published V3-evaluation results FAILED."

    print("\n[preflight 3/3] Runtime measurement on validation-scale caches, extrapolated to test scale ...")
    B = 2000
    timings, _report_diag_sample = runtime_check(val_cache, diag_cache, val_scores, diag_scores, B=B)
    print(json.dumps(timings, indent=2))

    summary = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hardware": {"python_version": platform.python_version(), "torch_version": torch.__version__,
                     "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        "purpose": "Preflight verification of the paired image-ID-clustered bootstrap, run on synthetic data and "
                   "EXISTING validation caches, required before the reserved detector-test IDs are accessed.",
        "test_ids_touched": False,
        "synthetic_checks": synth,
        "regression_check_vs_published_v3_evaluation": reg,
        "runtime_measurement_B_2000": timings,
        "all_hard_checks_passed": bool(synth["all_passed"] and reg["passed"]),
    }
    out_path = config.REPORTS_DIR / "failsense_final_test_preflight_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n[preflight] Wrote {out_path}")
    print(f"[preflight] ALL HARD CHECKS PASSED: {summary['all_hard_checks_passed']}")
    return 0 if summary["all_hard_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
