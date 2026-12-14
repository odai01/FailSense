#!/usr/bin/env python
"""Evaluate FailSense V2 (MCP-anchored residual learning) against FailSense
V1, ConfidNet, and the 4 training-free baselines (MCP, entropy, margin, SDN
confusion) -- 7 methods total.

Reuses, UNCHANGED: failsense.baselines, failsense.evaluation,
failsense.confidnet, failsense.failsense_v1 (V1's checkpoint/results are
never written to). Does NOT access the final test set and does NOT
overwrite any existing results file -- everything here is written to new,
separate paths.

Evaluation subsets:
  1. Clean validation data            -- detector_val cache, severity==0
  2. Seen-corruption diagnostic data  -- diagnostic_seen_corruption_val
                                          cache (existing val image IDs x
                                          gaussian_blur/saturate/spatter,
                                          all 5 severities)
  3. Unseen-corruption validation     -- detector_val cache, severity>0,
     data, incl. each severity          AND each severity_1..5 individually
  4. High-confidence error detection -- multi-coverage HCE analysis (same
                                          methodology/thresholds as the V1
                                          evaluation).

HCE SUBSET LABELING (corrected per review): the existing detector_val
cache has 12,000 samples = 2,000 CLEAN + 10,000 speckle_noise-CORRUPTED
(the one held-out, unseen-by-training corruption type). The ORIGINAL HCE
analysis here was computed on and intended to describe that FULL,
MIXED 12,000-sample set, but was mislabeled "detector_val_unseen_corruption"
-- misleadingly implying it was corrupted-only. That original, mixed-set
analysis is PRESERVED below (now correctly labeled
"detector_val_all_clean_and_speckle_noise"), and two NEW, separately
computed breakdowns are added using the SAME frozen checkpoints and
scores: "detector_val_clean_only" (severity==0, n=2,000) and
"detector_val_speckle_noise_corrupted_only" (severity>0, n=10,000). Each
of the three computes its OWN high-confidence-error mask
(failure & MCP>=0.9) and its own per-coverage accept/reject ranking
WITHIN that subset -- they are not simply a re-labeling of one shared
computation.

Additionally: analyzes the magnitude and direction of FailSense V2's
learned residual correction (the output BEFORE adding the MCP anchor)
across seen vs. unseen corruption types, to assess whether the MCP anchor
improves generalization and whether the residual's sign is stable across
corruption types (the mechanism V1 was shown to lack).

Writes (into results/failsense/v2/, nothing outside v2/ overwritten):
  - failsense_v2_results.csv / .json              (val cache, 7 methods x subsets)
  - failsense_v2_seen_corruption_results.csv       (diagnostic cache, 7 methods x subsets)
  - failsense_v2_hce_analysis.csv                  (val cache HCE: all/clean-only/speckle-only, multi-coverage)
  - failsense_v2_hce_analysis_seen_corruption.csv  (diagnostic cache HCE)
  - failsense_v2_residual_analysis.json
  - reports/failsense_v2_evaluation_summary.json

NOTE (post-hoc reorganization + review corrections): this script was
re-run once, from this corrected version, to (a) move its output
directory from results/failsense/ (flat) to results/failsense/v2/,
(b) fix the HCE subset mislabeling described above and add the two new
clean-only/speckle-only breakdowns, and (c) strengthen the zero-residual
verification to compare directly against an independently-computed
1-MCP. This is evaluation/inference only on already-frozen checkpoints
-- no model was retrained, and every number already reported for the
previously-existing subsets (clean, corrupted_all, severity_1..5,
seen-corruption breakdowns) is reproduced bit-for-bit identically.
"""
from __future__ import annotations

import datetime
import json
import platform
from typing import Dict

import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd
import torch

from failsense import baselines, config, confidnet, corruptions, detector_cache, evaluation, failsense_v1, failsense_v2, metrics, splits

RESULTS_DIR = config.PROJECT_ROOT / "results" / "failsense" / "v2"

ALL_METHODS = ("mcp", "entropy", "margin", "confusion", "confidnet", "failsense_v1", "failsense_v2")
METHOD_LABELS = {
    "mcp": "MCP", "entropy": "Entropy", "margin": "Margin", "confusion": "SDN Confusion",
    "confidnet": "ConfidNet", "failsense_v1": "FailSense V1", "failsense_v2": "FailSense V2",
}
HIGH_CONFIDENCE_THRESHOLD = 0.9
COVERAGE_LEVELS = (0.80, 0.90, 0.95, 0.99)
SEEN_CORRUPTIONS = corruptions.EXTRA_TRAIN_CORRUPTIONS  # (gaussian_blur, saturate, spatter)


def to_failure_score(name: str, raw: np.ndarray) -> np.ndarray:
    if name in ("mcp", "margin", "confidnet"):
        return -raw
    return raw  # entropy, confusion, failsense_v1, failsense_v2: already failure/uncertainty-oriented


def to_confidence(name: str, raw: np.ndarray) -> np.ndarray:
    if name in ("mcp", "margin", "confidnet"):
        return raw
    if name in ("failsense_v1", "failsense_v2"):
        return 1.0 - raw
    return -raw  # entropy, confusion


def compute_all_method_scores(cache, confusion_norm, cn_model, fs1_model, fs1_stats, fs2_model, fs2_stats, device) -> Dict[str, np.ndarray]:
    raw = baselines.compute_all_raw_scores(cache.final_logits, cache.probe1_logits, cache.probe2_logits, confusion_norm)
    with torch.no_grad():
        X3 = torch.from_numpy(cache.pooled_layer3).float().to(device)
        raw["confidnet"] = cn_model.predicted_tcp(X3).cpu().numpy()

        feats1 = failsense_v1.build_all_features(cache, fs1_stats)
        r1, p1, d1 = failsense_v1.split_features(feats1)
        r1_t, p1_t, d1_t = (torch.from_numpy(x).float().to(device) for x in (r1, p1, d1))
        raw["failsense_v1"] = fs1_model.failure_probability(r1_t, p1_t, d1_t).cpu().numpy()

        feats2 = failsense_v1.build_all_features(cache, fs2_stats)
        r2, p2, d2 = failsense_v1.split_features(feats2)
        r2_t, p2_t, d2_t = (torch.from_numpy(x).float().to(device) for x in (r2, p2, d2))
        baseline_logit = failsense_v2.compute_baseline_logit(cache)
        b_t = torch.from_numpy(baseline_logit).float().to(device)
        raw["failsense_v2"] = fs2_model.failure_probability(r2_t, p2_t, d2_t, b_t).cpu().numpy()
        raw["_failsense_v2_residual"] = fs2_model.residual_logit(r2_t, p2_t, d2_t).cpu().numpy()
        raw["_failsense_v2_baseline_logit"] = baseline_logit
    return raw


def evaluate_mask(raw_scores, failure_labels, mask, subset_name) -> list:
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


def corruption_mask(cache, name) -> np.ndarray:
    code = detector_cache.CORRUPTION_TO_CODE[name]
    return cache.corruption_codes == code


def accepted_mask_at_coverage(confidence: np.ndarray, coverage: float):
    n = len(confidence)
    order = np.argsort(-confidence, kind="mergesort")
    n_accept = int(round(coverage * n))
    mask = np.zeros(n, dtype=bool)
    mask[order[:n_accept]] = True
    return mask, n_accept, n - n_accept


def multi_coverage_hce_analysis(failure_labels: np.ndarray, severities: np.ndarray, raw_scores_all: dict, label: str) -> dict:
    """Computed on whatever (failure_labels, severities, raw_scores_all)
    the caller passes in -- the HCE mask (failure & MCP>=0.9) and every
    per-coverage accept/reject ranking are computed WITHIN that set. The
    caller controls the subset by slicing all three inputs identically
    (e.g. to a clean-only or corrupted-only mask) BEFORE calling this
    function; there is no cache/version-specific logic in here.
    """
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

    clean_mask = severities == 0
    return {
        "subset": label, "threshold_mcp": HIGH_CONFIDENCE_THRESHOLD,
        "n_total": n_total,
        "num_high_confidence_errors": n_hce,
        "num_high_confidence_errors_as_percent_of_all_failures": 100.0 * n_hce / max(1, int(failure.sum())),
        "hce_composition": {"clean": int(np.sum(hce_mask & clean_mask)), "corrupted": int(np.sum(hce_mask & ~clean_mask))},
        "random_baseline_note": (
            "Theoretical random-rejection reference: expected detection rate = (1-coverage)*100%."
        ),
        "rows": rows,
    }


def residual_subset_summary(cache, raw_scores, mask) -> dict:
    n = int(mask.sum())
    if n == 0:
        return {"n": 0}
    residual = raw_scores["_failsense_v2_residual"][mask]
    baseline_logit = raw_scores["_failsense_v2_baseline_logit"][mask]
    failure = cache.failure_labels[mask].astype(bool)
    mcp_fscore = to_failure_score("mcp", raw_scores["mcp"][mask])
    v1_fscore = to_failure_score("failsense_v1", raw_scores["failsense_v1"][mask])
    v2_fscore = to_failure_score("failsense_v2", raw_scores["failsense_v2"][mask])
    mcp_conf = to_confidence("mcp", raw_scores["mcp"][mask])
    v1_conf = to_confidence("failsense_v1", raw_scores["failsense_v1"][mask])
    v2_conf = to_confidence("failsense_v2", raw_scores["failsense_v2"][mask])

    def auroc_safe(fscore):
        if len(np.unique(failure)) < 2:
            return None
        return metrics.auroc(fscore, failure)

    corr = float(np.corrcoef(residual, failure.astype(np.float64))[0, 1]) if n > 1 and np.std(residual) > 0 else None
    return {
        "n": n,
        "residual_mean": float(residual.mean()), "residual_std": float(residual.std()),
        "residual_mean_abs": float(np.mean(np.abs(residual))),
        "fraction_positive": float(np.mean(residual > 0)), "fraction_negative": float(np.mean(residual < 0)),
        "residual_mean_given_correct": float(residual[~failure].mean()) if int((~failure).sum()) > 0 else None,
        "residual_mean_given_incorrect": float(residual[failure].mean()) if int(failure.sum()) > 0 else None,
        "pearson_corr_residual_vs_failure_label": corr,
        "baseline_logit_mean": float(baseline_logit.mean()),
        "auroc_mcp_alone": auroc_safe(mcp_fscore),
        "auroc_failsense_v1": auroc_safe(v1_fscore),
        "auroc_failsense_v2": auroc_safe(v2_fscore),
        "aurc_mcp_alone": metrics.aurc(mcp_conf, failure) if n > 0 else None,
        "aurc_failsense_v1": metrics.aurc(v1_conf, failure) if n > 0 else None,
        "aurc_failsense_v2": metrics.aurc(v2_conf, failure) if n > 0 else None,
    }


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[run_failsense_v2_evaluation] device = {device}")

    # ---- Load all frozen artifacts (V1 untouched, V2 new) ----
    fs1_model, fs1_stats = failsense_v1.load_checkpoint(device)
    fs2_model, fs2_stats = failsense_v2.load_checkpoint(device)
    assert all(not p.requires_grad for p in fs1_model.parameters())
    assert all(not p.requires_grad for p in fs2_model.parameters())
    cn_model = confidnet.load_checkpoint(device)
    assert all(not p.requires_grad for p in cn_model.parameters())
    print(f"[run_failsense_v2_evaluation] FailSense V1 loaded (frozen, {fs1_model.num_parameters()} params), "
          f"FailSense V2 loaded (frozen, {fs2_model.num_parameters()} params).")

    split = splits.load_split()
    train_cache = detector_cache.load_detector_cache("detector_train")
    val_cache = detector_cache.load_detector_cache("detector_val")
    diag_cache = detector_cache.load_detector_cache("diagnostic_seen_corruption_val")
    test_id_set = set(split.test_ids.tolist())
    assert test_id_set.isdisjoint(set(val_cache.image_ids.tolist()))
    assert test_id_set.isdisjoint(set(train_cache.image_ids.tolist()))
    assert test_id_set.isdisjoint(set(diag_cache.image_ids.tolist()))
    print("[run_failsense_v2_evaluation] Split isolation re-verified (incl. diagnostic cache).")

    # ---- REQUIRED VERIFICATION (STRENGTHENED, re-checked in eval context on a fresh model): ----
    # ---- zero residual -> 1-MCP, compared against an INDEPENDENTLY computed MCP           ----
    # ---- (failsense.baselines.mcp_score on the ORIGINAL final_logits), not a value         ----
    # ---- derived from failsense_v2's own anchor formula.                                   ----
    independent_mcp_val = baselines.mcp_score(val_cache.final_logits)
    zero_residual_check = failsense_v2.verify_zero_residual_reproduces_mcp(
        val_cache.final_logits, independent_mcp_val, device
    )
    print(f"[run_failsense_v2_evaluation] Zero-residual re-verification (fresh model, vs. independent 1-MCP): "
          f"{zero_residual_check}")
    assert zero_residual_check["passed"]

    confusion_norm = baselines.fit_confusion_normalization(
        train_cache.final_logits, [train_cache.probe1_logits, train_cache.probe2_logits]
    )

    val_scores = compute_all_method_scores(val_cache, confusion_norm, cn_model, fs1_model, fs1_stats, fs2_model, fs2_stats, device)
    diag_scores = compute_all_method_scores(diag_cache, confusion_norm, cn_model, fs1_model, fs1_stats, fs2_model, fs2_stats, device)

    # =========================================================================
    # Tasks 1 + 3: clean + unseen-corruption validation (incl. each severity)
    # =========================================================================
    val_rows = []
    for subset_name in evaluation.SUBSET_NAMES:  # clean, corrupted_all, severity_1..5
        mask = evaluation.subset_mask(val_cache.severities, subset_name)
        val_rows.extend(evaluate_mask(val_scores, val_cache.failure_labels, mask, subset_name))
    val_df = pd.DataFrame(val_rows)
    val_csv_path = RESULTS_DIR / "failsense_v2_results.csv"
    val_df.to_csv(val_csv_path, index=False)
    (RESULTS_DIR / "failsense_v2_results.json").write_text(json.dumps(val_rows, indent=2))
    print(f"[run_failsense_v2_evaluation] Wrote {val_csv_path} ({len(val_df)} rows)")
    print(val_df.to_string(index=False))

    # =========================================================================
    # Task 2: seen-corruption diagnostic validation data
    # =========================================================================
    diag_rows = []
    diag_rows.extend(evaluate_mask(diag_scores, diag_cache.failure_labels,
                                    np.ones(len(diag_cache.failure_labels), dtype=bool), "seen_corruption_all"))
    for name in SEEN_CORRUPTIONS:
        diag_rows.extend(evaluate_mask(diag_scores, diag_cache.failure_labels, corruption_mask(diag_cache, name),
                                        f"seen_corruption_{name}"))
    for sev in range(1, 6):
        mask = diag_cache.severities == sev
        diag_rows.extend(evaluate_mask(diag_scores, diag_cache.failure_labels, mask, f"seen_corruption_severity_{sev}"))
    diag_df = pd.DataFrame(diag_rows)
    diag_csv_path = RESULTS_DIR / "failsense_v2_seen_corruption_results.csv"
    diag_df.to_csv(diag_csv_path, index=False)
    print(f"[run_failsense_v2_evaluation] Wrote {diag_csv_path} ({len(diag_df)} rows)")
    print(diag_df.to_string(index=False))

    # =========================================================================
    # Task 4: HCE analysis. The existing detector_val cache (12,000 samples)
    # is 2,000 CLEAN + 10,000 speckle_noise-CORRUPTED -- the ORIGINAL
    # analysis here (now correctly labeled "detector_val_all_clean_and_speckle_noise")
    # covered that FULL mixed set. It is PRESERVED below unchanged, and two
    # NEW breakdowns (clean-only, speckle-only) are added, each computing
    # its own HCE mask and coverage ranking strictly within that subset.
    # =========================================================================
    val_clean_mask = val_cache.severities == 0
    val_corrupted_mask = val_cache.severities > 0

    hce_val_all = multi_coverage_hce_analysis(
        val_cache.failure_labels, val_cache.severities, val_scores, "detector_val_all_clean_and_speckle_noise"
    )
    hce_val_clean = multi_coverage_hce_analysis(
        val_cache.failure_labels[val_clean_mask], val_cache.severities[val_clean_mask],
        {k: v[val_clean_mask] for k, v in val_scores.items()}, "detector_val_clean_only",
    )
    hce_val_speckle = multi_coverage_hce_analysis(
        val_cache.failure_labels[val_corrupted_mask], val_cache.severities[val_corrupted_mask],
        {k: v[val_corrupted_mask] for k, v in val_scores.items()}, "detector_val_speckle_noise_corrupted_only",
    )
    hce_val_df = pd.concat(
        [pd.DataFrame(hce_val_all["rows"]), pd.DataFrame(hce_val_clean["rows"]), pd.DataFrame(hce_val_speckle["rows"])],
        ignore_index=True,
    )
    hce_val_csv = RESULTS_DIR / "failsense_v2_hce_analysis.csv"
    hce_val_df.to_csv(hce_val_csv, index=False)
    print(f"[run_failsense_v2_evaluation] Wrote {hce_val_csv} ({len(hce_val_df)} rows: "
          f"all/clean-only/speckle-only x 7 methods x 4 coverage levels)")
    print(hce_val_df.to_string(index=False))

    hce_diag = multi_coverage_hce_analysis(
        diag_cache.failure_labels, diag_cache.severities, diag_scores, "diagnostic_seen_corruption_val"
    )
    hce_diag_df = pd.DataFrame(hce_diag["rows"])
    hce_diag_csv = RESULTS_DIR / "failsense_v2_hce_analysis_seen_corruption.csv"
    hce_diag_df.to_csv(hce_diag_csv, index=False)
    print(f"[run_failsense_v2_evaluation] Wrote {hce_diag_csv}")

    # =========================================================================
    # Residual magnitude/direction analysis across seen vs unseen corruptions
    # =========================================================================
    residual_subsets = {
        "val_clean": (val_cache, val_cache.severities == 0, val_scores),
        "val_unseen_corruption_all": (val_cache, val_cache.severities > 0, val_scores),
    }
    for sev in range(1, 6):
        residual_subsets[f"val_unseen_corruption_severity_{sev}"] = (val_cache, val_cache.severities == sev, val_scores)
    residual_subsets["diag_seen_corruption_all"] = (diag_cache, np.ones(len(diag_cache.failure_labels), dtype=bool), diag_scores)
    for name in SEEN_CORRUPTIONS:
        residual_subsets[f"diag_seen_{name}"] = (diag_cache, corruption_mask(diag_cache, name), diag_scores)

    residual_report = {
        name: residual_subset_summary(cache, scores, mask)
        for name, (cache, mask, scores) in residual_subsets.items()
    }
    residual_json_path = RESULTS_DIR / "failsense_v2_residual_analysis.json"
    residual_json_path.write_text(json.dumps(residual_report, indent=2))
    print(f"[run_failsense_v2_evaluation] Wrote {residual_json_path}")
    print(json.dumps(residual_report, indent=2))

    # =========================================================================
    # Consolidated summary
    # =========================================================================
    training_summary = json.loads((config.REPORTS_DIR / "failsense_v2_training_summary.json").read_text())
    key_comparison = {
        "val_corrupted_all_auroc": {
            name: float(val_df[(val_df.subset == "corrupted_all") & (val_df.method == name)]["auroc"].iloc[0])
            for name in ALL_METHODS
        },
        "val_clean_auroc": {
            name: float(val_df[(val_df.subset == "clean") & (val_df.method == name)]["auroc"].iloc[0])
            for name in ALL_METHODS
        },
        "diag_seen_corruption_all_auroc": {
            name: float(diag_df[(diag_df.subset == "seen_corruption_all") & (diag_df.method == name)]["auroc"].iloc[0])
            for name in ALL_METHODS
        },
    }
    summary = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hardware": {"python_version": platform.python_version(), "torch_version": torch.__version__,
                     "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        "architecture": training_summary["architecture"],
        "architecture_description": training_summary["architecture_description"],
        "hyperparameters": training_summary["hyperparameters"],
        "training_result": training_summary["training_result"],
        "mcp_anchor_verification": training_summary["mcp_anchor_verification"],
        "zero_residual_reproduces_mcp_verification_training_time": training_summary.get(
            "zero_residual_reproduces_mcp_verification"
        ),
        "zero_residual_reproduces_mcp_verification_eval_time_strengthened": zero_residual_check,
        "feature_verification": training_summary["feature_verification"],
        "split_isolation": training_summary["split_isolation"],
        "reload_verification": training_summary["reload_verification"],
        "failsense_v1_untouched": training_summary["failsense_v1_untouched"],
        "key_auroc_comparison": key_comparison,
        "high_confidence_error_analysis": {
            "detector_val_all_clean_and_speckle_noise": hce_val_all,
            "detector_val_clean_only": hce_val_clean,
            "detector_val_speckle_noise_corrupted_only": hce_val_speckle,
            "diagnostic_seen_corruption_val": hce_diag,
        },
        "caveats": [
            "The training-time zero_residual_reproduces_mcp_verification field above (from the "
            "ORIGINAL training run, not re-executed) compared the model's output against "
            "sigmoid(baseline_logit) -- i.e. an internal algebraic-inverse check. The "
            "'...eval_time_strengthened' field is the CURRENT, strengthened check: it compares "
            "directly against (1 - independent MCP), where the MCP is computed by "
            "failsense.baselines.mcp_score on the original final_logits, independently of "
            "failsense_v2's own anchor formula.",
            "'Epoch zero' (the untrained, pure-MCP state) was never itself a candidate in V2's "
            "checkpoint-selection loop -- selection only compares validation AURC AFTER each of "
            "epochs 1..N's gradient updates. best_epoch=1 means epoch 1 scored best AMONG THE "
            "EVALUATED EPOCHS, not that the untrained anchor competed in and lost that selection.",
            "Zero-initializing the residual network guarantees equality to the MCP-based failure "
            "score ONLY at construction (epoch zero). It is NOT a theoretical guarantee that the "
            "TRAINED model performs at or above MCP on any subset -- empirically, on the "
            "unseen-corruption validation subset, trained FailSense V2's AUROC (0.7728) is below "
            "plain MCP's (0.7820).",
            "The epoch-to-epoch validation AUROC trend on the unseen-corruption subset during "
            "training (see reports/failsense_v2_training_summary.json's training_curve) declines "
            "OVERALL from epoch 1 to epoch 16, but is NOT strictly monotonic -- epochs 4, 10, 14 "
            "and 16 each show a small increase over the immediately preceding epoch. No causal "
            "mechanism is established by this trend alone; it is reported descriptively, alongside "
            "(not in place of) the separate, independent residual-direction analysis in "
            "failsense_v2_residual_analysis.json.",
        ],
        "results_files": {
            "val_results_csv": str(val_csv_path), "seen_corruption_results_csv": str(diag_csv_path),
            "hce_val_csv": str(hce_val_csv), "hce_diag_csv": str(hce_diag_csv),
            "residual_analysis_json": str(residual_json_path),
        },
    }
    out_path = config.REPORTS_DIR / "failsense_v2_evaluation_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"[run_failsense_v2_evaluation] Wrote {out_path}")
    print("\n[run_failsense_v2_evaluation] Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
