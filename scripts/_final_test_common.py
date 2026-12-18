"""Shared scoring/metrics/HCE/bootstrap building blocks for the final
held-out test evaluation -- used UNCHANGED by both:
  - verify_bootstrap_preflight.py (runs this exact code on the EXISTING,
    already-spent detector_val / diagnostic_seen_corruption_val caches,
    before the reserved test set is ever touched), and
  - run_final_test_evaluation.py (runs this exact code on the new test
    caches).

Running the identical code path on validation data first, and only then
on test data, is itself part of the correctness argument: nothing here is
written or tuned differently once test data is involved.

All scoring reuses the project's existing, authoritative implementations
(failsense.baselines, failsense.metrics, failsense.confidnet,
failsense.failsense_v1/v2/v3, failsense.failsense_ablations) exactly as
they are used in scripts/run_failsense_v3_evaluation.py -- not
re-implemented here, not using failsense.gpu_inference (that module is
documented as non-authoritative, built only for the efficiency benchmark).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from failsense import baselines, bootstrap as bootstrap_mod, confidnet, corruptions, detector_cache, \
    failsense_ablations, failsense_v1, failsense_v2, failsense_v3, metrics, splits

ABLATION_NAMES = failsense_ablations.ABLATION_CONFIG_NAMES  # (repr_only, repr_prob, prob_disagree)
ALL_METHODS = ("mcp", "entropy", "margin", "confusion", "confidnet") + ABLATION_NAMES + ("full_v1", "v2", "v3")
METHOD_LABELS = {
    "mcp": "MCP", "entropy": "Entropy", "margin": "Margin", "confusion": "SDN Confusion", "confidnet": "ConfidNet",
    "repr_only": "Repr-only (64d)", "repr_prob": "Repr+Prob (142d)", "prob_disagree": "Prob+Disagree (36d)",
    "full_v1": "Full FailSense V1 (148d)", "v2": "FailSense V2 (MCP-anchored)", "v3": "FailSense V3 (feature-group dropout)",
}
METHOD_COLORS = {
    "mcp": "#999999", "entropy": "#bbbbbb", "margin": "#cccccc", "confusion": "#d62728", "confidnet": "#9467bd",
    "repr_only": "#1f77b4", "repr_prob": "#2ca02c", "prob_disagree": "#ff7f0e",
    "full_v1": "#17becf", "v2": "#8c564b", "v3": "#e377c2",
}  # matches scripts/run_failsense_v3_evaluation.py's palette exactly, for visual continuity across reports
SEEN_CORRUPTIONS = corruptions.EXTRA_TRAIN_CORRUPTIONS  # (gaussian_blur, saturate, spatter)
STANDARD_CORRUPTIONS = corruptions.STANDARD_CORRUPTIONS  # 15, reserved for final testing
PRIMARY_METHOD = "full_v1"


def to_failure_score(name: str, raw: np.ndarray) -> np.ndarray:
    if name in ("mcp", "margin", "confidnet"):
        return -raw
    return raw


def to_confidence(name: str, raw: np.ndarray) -> np.ndarray:
    if name in ("mcp", "margin", "confidnet"):
        return raw
    if name in ("entropy", "confusion"):
        return -raw
    return 1.0 - raw  # all FailSense variants (full_v1, v2, v3, ablations) output failure probability directly


class FrozenArtifacts:
    def __init__(self, device: torch.device):
        self.device = device
        self.fs1_model, self.fs1_stats = failsense_v1.load_checkpoint(device)
        self.fs2_model, self.fs2_stats = failsense_v2.load_checkpoint(device)
        self.fs3_model, self.fs3_stats, _fs3_mean_fill = failsense_v3.load_checkpoint(device)
        self.cn_model = confidnet.load_checkpoint(device)
        self.ablation_models = {name: failsense_ablations.load_checkpoint(name, device) for name in ABLATION_NAMES}

        for p_iter in (
            self.fs1_model.parameters(), self.fs2_model.parameters(), self.fs3_model.parameters(),
            self.cn_model.parameters(),
        ):
            assert all(not p.requires_grad for p in p_iter)
        for name, (m, _stats) in self.ablation_models.items():
            assert all(not p.requires_grad for p in m.parameters())

        train_cache = detector_cache.load_detector_cache("detector_train")
        self.confusion_norm = baselines.fit_confusion_normalization(
            train_cache.final_logits, [train_cache.probe1_logits, train_cache.probe2_logits]
        )


def compute_all_method_scores(cache, artifacts: FrozenArtifacts) -> Dict[str, np.ndarray]:
    device = artifacts.device
    raw = baselines.compute_all_raw_scores(
        cache.final_logits, cache.probe1_logits, cache.probe2_logits, artifacts.confusion_norm
    )
    with torch.no_grad():
        X3 = torch.from_numpy(cache.pooled_layer3).float().to(device)
        raw["confidnet"] = artifacts.cn_model.predicted_tcp(X3).cpu().numpy()

        for name in ABLATION_NAMES:
            model, stats = artifacts.ablation_models[name]
            feats = failsense_ablations.build_ablation_features(cache, name, stats)
            x_t = torch.from_numpy(feats).float().to(device)
            raw[name] = model.failure_probability(x_t).cpu().numpy()

        feats1 = failsense_v1.build_all_features(cache, artifacts.fs1_stats)
        r1, p1, d1 = failsense_v1.split_features(feats1)
        r1_t, p1_t, d1_t = (torch.from_numpy(x).float().to(device) for x in (r1, p1, d1))
        raw["full_v1"] = artifacts.fs1_model.failure_probability(r1_t, p1_t, d1_t).cpu().numpy()

        feats2 = failsense_v1.build_all_features(cache, artifacts.fs2_stats)
        r2, p2, d2 = failsense_v1.split_features(feats2)
        r2_t, p2_t, d2_t = (torch.from_numpy(x).float().to(device) for x in (r2, p2, d2))
        baseline_logit = failsense_v2.compute_baseline_logit(cache)
        b_t = torch.from_numpy(baseline_logit).float().to(device)
        raw["v2"] = artifacts.fs2_model.failure_probability(r2_t, p2_t, d2_t, b_t).cpu().numpy()

        feats3 = failsense_v1.build_all_features(cache, artifacts.fs3_stats)
        r3, p3, d3 = failsense_v1.split_features(feats3)
        r3_t, p3_t, d3_t = (torch.from_numpy(x).float().to(device) for x in (r3, p3, d3))
        raw["v3"] = artifacts.fs3_model.failure_probability(r3_t, p3_t, d3_t).cpu().numpy()
    return raw


def corruption_mask(cache, name) -> np.ndarray:
    code = detector_cache.CORRUPTION_TO_CODE[name]
    return cache.corruption_codes == code


# --------------------------------------------------------------------------
# Score-only, chunked storage: used ONLY for the final-test clean+unseen
# pool (228,000 records), to avoid ever writing the full ~135MB raw-feature
# cache that triggered the storage-quota failures. Stores exactly what every
# downstream analysis (AUROC/AUPRC/AURC, HCE, bootstrap, risk-coverage)
# actually consumes: each method's SCORE (the same float32 value
# `compute_all_method_scores` would have produced -- same code, same
# dtype, same precision, no raw features retained) plus the row metadata
# (image_id, failure_label, corruption_code, severity). The existing
# full-feature cache format (detector_cache.py) is UNCHANGED and still used
# for every other cache in this project, including the seen-corruption
# test cache, which already saved successfully.
# --------------------------------------------------------------------------

@dataclass
class ScoresOnlyData:
    scores: Dict[str, np.ndarray]
    failure_labels: np.ndarray
    image_ids: np.ndarray
    corruption_codes: np.ndarray
    severities: np.ndarray


def save_scores_only_chunk(path: Path, chunk: ScoresOnlyData) -> None:
    arrays = {f"score__{name}": arr.astype(np.float32) for name, arr in chunk.scores.items()}
    arrays.update({
        "failure_labels": chunk.failure_labels.astype(np.int64),
        "image_ids": chunk.image_ids.astype(np.int64),
        "corruption_codes": chunk.corruption_codes.astype(np.int8),
        "severities": chunk.severities.astype(np.int8),
    })
    tmp_path = path.with_suffix(".tmp.npz")
    np.savez(tmp_path, **arrays)
    tmp_path.rename(path)  # atomic on the same filesystem -- a half-written file never lands at `path`


def load_scores_only_chunk(path: Path) -> ScoresOnlyData:
    data = np.load(path)
    scores = {k[len("score__"):]: data[k] for k in data.files if k.startswith("score__")}
    return ScoresOnlyData(
        scores=scores, failure_labels=data["failure_labels"], image_ids=data["image_ids"],
        corruption_codes=data["corruption_codes"], severities=data["severities"],
    )


def verify_scores_only_chunk_integrity(path: Path, expected_num_records: int) -> dict:
    try:
        chunk = load_scores_only_chunk(path)
    except Exception as e:  # noqa: BLE001
        return {"passed": False, "error": f"{type(e).__name__}: {e}"}
    checks = {
        "all_methods_present": set(chunk.scores.keys()) == set(ALL_METHODS),
        "length_matches_expected": len(chunk.failure_labels) == expected_num_records,
        "all_arrays_same_length": len({len(v) for v in chunk.scores.values()} | {
            len(chunk.failure_labels), len(chunk.image_ids), len(chunk.corruption_codes), len(chunk.severities)
        }) == 1,
        "no_nan_or_inf": all(np.isfinite(v).all() for v in chunk.scores.values()),
    }
    checks["passed"] = all(checks.values())
    return checks


def concatenate_scores_only(chunks: List[ScoresOnlyData]) -> ScoresOnlyData:
    return ScoresOnlyData(
        scores={name: np.concatenate([c.scores[name] for c in chunks]) for name in ALL_METHODS},
        failure_labels=np.concatenate([c.failure_labels for c in chunks]),
        image_ids=np.concatenate([c.image_ids for c in chunks]),
        corruption_codes=np.concatenate([c.corruption_codes for c in chunks]),
        severities=np.concatenate([c.severities for c in chunks]),
    )


def evaluate_mask(raw_scores: Dict[str, np.ndarray], failure_labels: np.ndarray, mask: np.ndarray, subset_name: str) -> List[dict]:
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


def macro_average_rows(per_type_rows: List[dict], subset_name: str) -> List[dict]:
    """Unweighted mean of AUROC/AUPRC/AURC across the per-corruption-type
    rows already computed for ``subset_name``'s constituent corruption
    types, one output row per method. NaNs (e.g. a type/method combo with
    zero positives) are excluded from the mean, not treated as zero.
    """
    by_method: Dict[str, List[dict]] = {}
    for r in per_type_rows:
        by_method.setdefault(r["method"], []).append(r)
    out = []
    for name in ALL_METHODS:
        rs = by_method.get(name, [])
        if not rs:
            continue
        aurocs = np.array([r["auroc"] for r in rs], dtype=np.float64)
        auprcs = np.array([r["auprc"] for r in rs], dtype=np.float64)
        aurcs = np.array([r["aurc"] for r in rs], dtype=np.float64)
        out.append({
            "subset": subset_name, "method": name, "num_types_averaged": len(rs),
            "macro_auroc": float(np.nanmean(aurocs)), "macro_auprc": float(np.nanmean(auprcs)),
            "macro_aurc": float(np.nanmean(aurcs)),
        })
    return out


# --------------------------------------------------------------------------
# High-confidence-error (HCE) analysis -- same methodology used for V1/V2/ablations.
# --------------------------------------------------------------------------
HIGH_CONFIDENCE_THRESHOLD = 0.9
COVERAGE_LEVELS = (0.80, 0.90, 0.95, 0.99)


def accepted_mask_at_coverage(confidence: np.ndarray, coverage: float):
    n = len(confidence)
    order = np.argsort(-confidence, kind="mergesort")
    n_accept = int(round(coverage * n))
    mask = np.zeros(n, dtype=bool)
    mask[order[:n_accept]] = True
    return mask, n_accept, n - n_accept


def multi_coverage_hce_analysis(failure_labels: np.ndarray, severities: np.ndarray, raw_scores_all: dict, label: str) -> dict:
    mcp_conf = raw_scores_all["mcp"]
    failure = failure_labels.astype(bool)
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
                "subset": label, "method": name, "coverage": c, "n_total": n_total, "n_accepted": n_acc, "n_rejected": n_rej,
                "n_high_confidence_errors": n_hce, "hce_rejected_count": hce_rejected,
                "hce_accepted_count_missed": hce_accepted, "hce_detection_rate_percent": detection_rate,
                "random_rejection_expected_detection_rate_percent": random_rate,
                "detection_rate_minus_random_baseline_pp": (
                    (detection_rate - random_rate) if detection_rate is not None else None
                ),
            })

    return {
        "subset": label, "threshold_mcp": HIGH_CONFIDENCE_THRESHOLD,
        "n_total": n_total,
        "num_high_confidence_errors": n_hce,
        "num_high_confidence_errors_as_percent_of_all_failures": (
            100.0 * n_hce / max(1, int(failure.sum()))
        ),
        "random_baseline_note": "Theoretical random-rejection reference: expected detection rate = (1-coverage)*100%.",
        "rows": rows,
    }


# --------------------------------------------------------------------------
# Paired, image-ID-clustered bootstrap: own-metric CIs + paired V1-vs-other diffs.
# --------------------------------------------------------------------------

def bootstrap_subset_report(
    image_ids: np.ndarray,
    fscore_by_method: Dict[str, np.ndarray],
    conf_by_method: Dict[str, np.ndarray],
    failure_labels: np.ndarray,
    corruption_codes: np.ndarray,
    corruption_type_names: List[str],
    subset_label: str,
    B: int,
    seed: int,
    methods: List[str],
    include_macro_average: bool,
) -> dict:
    """``fscore_by_method``/``conf_by_method``: already restricted to this
    subset's rows (so ``image_ids``/``failure_labels``/``corruption_codes``
    are all the SAME length and index space). Returns point estimates,
    per-method 95% CIs, and paired full_v1-vs-other-method difference CIs
    for AUROC/AUPRC/AURC -- plus, if requested, the same for the
    macro-average-over-corruption-type version of each metric.
    """
    id_to_rows = bootstrap_mod.build_id_to_row_indices(image_ids)
    unique_ids = np.unique(image_ids)
    resamples = bootstrap_mod.generate_resample_row_indices(id_to_rows, unique_ids, B=B, seed=seed)

    code_by_name = (
        {name: detector_cache.CORRUPTION_TO_CODE[name] for name in corruption_type_names}
        if include_macro_average else {}
    )

    def pooled_metric_fn(method: str, metric_name: str):
        fscore = fscore_by_method[method]
        conf = conf_by_method[method]
        fail = failure_labels

        def fn(row_idx: np.ndarray) -> float:
            if metric_name == "auroc":
                return metrics.auroc(fscore[row_idx], fail[row_idx])
            if metric_name == "auprc":
                return metrics.auprc(fscore[row_idx], fail[row_idx])
            return metrics.aurc(conf[row_idx], fail[row_idx])

        return fn

    def macro_metric_fn(method: str, metric_name: str):
        fscore = fscore_by_method[method]
        conf = conf_by_method[method]
        fail = failure_labels
        codes = corruption_codes

        def fn(row_idx: np.ndarray) -> float:
            vals = []
            for name in corruption_type_names:
                type_rows = row_idx[codes[row_idx] == code_by_name[name]]
                if len(type_rows) == 0:
                    continue
                if metric_name == "auroc":
                    v = metrics.auroc(fscore[type_rows], fail[type_rows])
                elif metric_name == "auprc":
                    v = metrics.auprc(fscore[type_rows], fail[type_rows])
                else:
                    v = metrics.aurc(conf[type_rows], fail[type_rows])
                vals.append(v)
            vals_arr = np.array(vals, dtype=np.float64)
            return float(np.nanmean(vals_arr)) if len(vals_arr) > 0 else float("nan")

        return fn

    metric_names = ("auroc", "auprc", "aurc")
    result: dict = {"subset": subset_label, "n_bootstrap": B, "seed": seed, "methods": {}}

    all_metric_fns = {"pooled": pooled_metric_fn}
    if include_macro_average:
        all_metric_fns["macro"] = macro_metric_fn

    full_idx = np.arange(len(failure_labels))
    series_cache: Dict[Tuple[str, str, str], np.ndarray] = {}

    for method in methods:
        result["methods"][method] = {}
        for agg_name, fn_builder in all_metric_fns.items():
            result["methods"][method][agg_name] = {}
            for metric_name in metric_names:
                fn = fn_builder(method, metric_name)
                point = fn(full_idx)
                series = bootstrap_mod.bootstrap_metric_series(resamples, fn)
                series_cache[(method, agg_name, metric_name)] = series
                ci = bootstrap_mod.percentile_ci(series, point)
                result["methods"][method][agg_name][metric_name] = {
                    "point_estimate": ci.point_estimate, "ci_lower": ci.ci_lower, "ci_upper": ci.ci_upper,
                    "bootstrap_mean": ci.bootstrap_mean, "bootstrap_std": ci.bootstrap_std,
                }

    # Paired differences: PRIMARY_METHOD minus every other requested method.
    result["paired_diff_vs_full_v1"] = {}
    if PRIMARY_METHOD in methods:
        for method in methods:
            if method == PRIMARY_METHOD:
                continue
            result["paired_diff_vs_full_v1"][method] = {}
            for agg_name in all_metric_fns:
                result["paired_diff_vs_full_v1"][method][agg_name] = {}
                for metric_name in metric_names:
                    s_primary = series_cache[(PRIMARY_METHOD, agg_name, metric_name)]
                    s_other = series_cache[(method, agg_name, metric_name)]
                    diff_series = s_primary - s_other
                    point_primary = result["methods"][PRIMARY_METHOD][agg_name][metric_name]["point_estimate"]
                    point_other = result["methods"][method][agg_name][metric_name]["point_estimate"]
                    diff_point = point_primary - point_other
                    ci = bootstrap_mod.percentile_ci(diff_series, diff_point)
                    result["paired_diff_vs_full_v1"][method][agg_name][metric_name] = {
                        "point_estimate_diff": ci.point_estimate, "ci_lower": ci.ci_lower, "ci_upper": ci.ci_upper,
                        "bootstrap_mean": ci.bootstrap_mean, "bootstrap_std": ci.bootstrap_std,
                        "excludes_zero": bool(ci.ci_lower > 0 or ci.ci_upper < 0),
                    }
    return result
