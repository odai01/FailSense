#!/usr/bin/env python
"""Controlled correctness tests for failsense.metrics, as required before
using them for any baseline evaluation.

Two kinds of checks:
  1. Small, hand-worked examples with known-by-construction ground truth
     (perfect separation -> AUROC=1.0, inverted -> AUROC=0.0, no signal ->
     AUROC=0.5, etc.)
  2. Cross-validation against scikit-learn's independent implementations
     of AUROC/AUPRC over many random examples (sklearn is used here ONLY
     as an external correctness check, not as the implementation).

Exits 0 and prints "ALL TESTS PASSED" iff every check passes; otherwise
prints the failing case and exits 1.
"""
from __future__ import annotations

import sys

import _bootstrap  # noqa: F401

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from failsense import metrics

failures = []


def check(name: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" -- {detail}" if detail and not condition else ""))
    if not condition:
        failures.append(name)


def approx(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol


def main() -> int:
    rng = np.random.default_rng(0)

    # ---- 1. Hand-worked controlled examples ----

    # Perfect separation: all failures score strictly higher than all correct.
    scores = np.array([0.1, 0.2, 0.3, 0.9, 0.95, 1.0])
    labels = np.array([0, 0, 0, 1, 1, 1])
    check("perfect separation -> AUROC=1.0", approx(metrics.auroc(scores, labels), 1.0),
          detail=str(metrics.auroc(scores, labels)))
    check("perfect separation -> AUPRC=1.0", approx(metrics.auprc(scores, labels), 1.0),
          detail=str(metrics.auprc(scores, labels)))

    # Perfectly inverted: all failures score strictly lower.
    scores_inv = np.array([0.9, 0.95, 1.0, 0.1, 0.2, 0.3])
    labels_inv = np.array([0, 0, 0, 1, 1, 1])
    check("inverted separation -> AUROC=0.0", approx(metrics.auroc(scores_inv, labels_inv), 0.0),
          detail=str(metrics.auroc(scores_inv, labels_inv)))

    # All scores tied -> AUROC must be exactly 0.5 (no discriminative power).
    tied_scores = np.ones(10)
    tied_labels = np.array([0, 1] * 5)
    check("all-tied scores -> AUROC=0.5", approx(metrics.auroc(tied_scores, tied_labels), 0.5),
          detail=str(metrics.auroc(tied_scores, tied_labels)))

    # Only one class present -> AUROC/AUPRC must be NaN (undefined), not crash.
    one_class_scores = rng.normal(size=20)
    one_class_labels = np.zeros(20, dtype=np.int64)
    auroc_one_class = metrics.auroc(one_class_scores, one_class_labels)
    check("single-class labels -> AUROC is NaN", np.isnan(auroc_one_class), detail=str(auroc_one_class))

    # Zero failures in the whole set -> AURC must be exactly 0 regardless of
    # ranking (risk is 0 at every coverage level).
    no_failure_conf = rng.normal(size=10)
    no_failure_labels = np.zeros(10, dtype=np.int64)
    aurc_no_failures = metrics.aurc(no_failure_conf, no_failure_labels)
    check("zero failures -> AURC=0.0", approx(aurc_no_failures, 0.0, tol=1e-9), detail=str(aurc_no_failures))

    # Fixed label set (2 failures, 3 correct): compare the BEST possible
    # ranking (failures given the lowest confidence, accepted last) against
    # the WORST possible ranking (failures given the highest confidence,
    # accepted first) of that *same* label multiset. Best must be strictly
    # lower than worst, and best must equal the explicit prefix-sum formula.
    fixed_labels = np.array([1, 1, 0, 0, 0])  # samples 0,1 are failures; 2,3,4 are correct
    best_conf = np.array([0.1, 0.2, 0.8, 0.9, 1.0])  # failures (0,1) get the two LOWEST confidences
    worst_conf = np.array([0.9, 1.0, 0.1, 0.2, 0.3])  # failures (0,1) get the two HIGHEST confidences
    aurc_best = metrics.aurc(best_conf, fixed_labels)
    aurc_worst = metrics.aurc(worst_conf, fixed_labels)
    check(
        "best ranking of a fixed label set -> strictly lower AURC than worst ranking",
        aurc_best < aurc_worst,
        detail=f"best={aurc_best}, worst={aurc_worst}",
    )
    # Hand-computed expected AURC for the "worst" case above: sorted by
    # confidence desc -> labels [1,1,0,0,0], risk = [1, 1, 2/3, 1/2, 2/5],
    # coverage = [.2,.4,.6,.8,1.0], anchored at (0,0):
    expected_worst = (
        (0.2 - 0.0) * (1.0 + 0.0) / 2
        + (0.4 - 0.2) * (1.0 + 1.0) / 2
        + (0.6 - 0.4) * (2 / 3 + 1.0) / 2
        + (0.8 - 0.6) * (1 / 2 + 2 / 3) / 2
        + (1.0 - 0.8) * (2 / 5 + 1 / 2) / 2
    )
    check(
        "worst-ranking AURC matches hand-computed trapezoidal value",
        approx(aurc_worst, expected_worst, tol=1e-9),
        detail=f"got={aurc_worst}, expected={expected_worst}",
    )

    # Risk-coverage curve sanity: coverage must be strictly increasing from
    # 1/N to 1.0, and risk must be a valid proportion in [0, 1] everywhere.
    cov, risk = metrics.risk_coverage_curve(worst_conf, fixed_labels)
    n = len(fixed_labels)
    check(
        "risk_coverage_curve coverage sweeps 1/N..1.0",
        approx(cov[0], 1.0 / n) and approx(cov[-1], 1.0),
        detail=str((cov[0], cov[-1])),
    )
    check("risk_coverage_curve risk in [0,1]", bool(np.all((risk >= 0) & (risk <= 1))))

    # ---- Tie-handling tests (added per review: AUPRC order-dependency bug) ----

    # Tied scores: two samples share score 0.5 (one positive, one negative).
    # AP must be IDENTICAL regardless of which order the tied pair appears in
    # the input -- a naive per-sample (ungrouped) implementation fails this.
    tie_scores_a = np.array([0.9, 0.5, 0.5, 0.1])
    tie_labels_a = np.array([1, 1, 0, 0])  # tied pair: index1=positive, index2=negative
    tie_scores_b = np.array([0.9, 0.5, 0.5, 0.1])
    tie_labels_b = np.array([1, 0, 1, 0])  # same tied pair, swapped order
    ap_a = metrics.auprc(tie_scores_a, tie_labels_a)
    ap_b = metrics.auprc(tie_scores_b, tie_labels_b)
    check(
        "AUPRC with tied scores is invariant to the tied samples' order",
        approx(ap_a, ap_b, tol=1e-12),
        detail=f"order_a={ap_a}, order_b={ap_b}",
    )
    # Hand-computed expected value (grouping the tie as one threshold step):
    # thresholds desc: 0.9 (P=1.0,R=0.5), 0.5-tied (P=2/3,R=1.0), 0.1 (no recall gain)
    expected_tied_ap = (0.5 - 0.0) * 1.0 + (1.0 - 0.5) * (2 / 3)
    check(
        "tied-score AUPRC matches hand-computed grouped-threshold value",
        approx(ap_a, expected_tied_ap, tol=1e-9),
        detail=f"got={ap_a}, expected={expected_tied_ap}",
    )
    check(
        "tied-score AUPRC matches sklearn.average_precision_score",
        approx(ap_a, average_precision_score(tie_labels_a, tie_scores_a), tol=1e-9),
        detail=f"ours={ap_a}, sklearn={average_precision_score(tie_labels_a, tie_scores_a)}",
    )

    # Reordered (shuffled, no ties) samples: AP must not depend on input order at all.
    rng_reorder = np.random.default_rng(1)
    reorder_scores = rng_reorder.normal(size=40)
    reorder_labels = (reorder_scores + rng_reorder.normal(scale=1.0, size=40) > 0).astype(np.int64)
    perm = rng_reorder.permutation(40)
    ap_original = metrics.auprc(reorder_scores, reorder_labels)
    ap_permuted = metrics.auprc(reorder_scores[perm], reorder_labels[perm])
    check(
        "AUPRC is invariant to reordering the (non-tied) sample set",
        approx(ap_original, ap_permuted, tol=1e-12),
        detail=f"original={ap_original}, permuted={ap_permuted}",
    )

    # Single-class labels: the two cases are NOT symmetric (see metrics.py's
    # auprc() docstring/comment for the documented convention).
    #  - all-NEGATIVE (n_pos=0): recall is genuinely undefined (0/0) -> NaN,
    #    a deliberate choice that differs from sklearn's 0.0 special-case.
    #  - all-POSITIVE: precision is trivially 1.0 throughout (no negatives
    #    to misrank) -> AP=1.0 is well-defined and matches sklearn exactly.
    single_class_scores = rng.normal(size=15)
    single_class_labels_pos = np.ones(15, dtype=np.int64)
    ap_single_class_pos = metrics.auprc(single_class_scores, single_class_labels_pos)
    check(
        "AUPRC with single-class (all-positive) labels is 1.0 (matches sklearn)",
        approx(ap_single_class_pos, 1.0, tol=1e-9)
        and approx(ap_single_class_pos, average_precision_score(single_class_labels_pos, single_class_scores), tol=1e-9),
        detail=str(ap_single_class_pos),
    )
    single_class_labels_neg = np.zeros(15, dtype=np.int64)
    ap_single_class_neg = metrics.auprc(single_class_scores, single_class_labels_neg)
    check("AUPRC with single-class (all-negative) labels is NaN (our documented convention)",
          np.isnan(ap_single_class_neg), detail=str(ap_single_class_neg))

    # AURC / risk_coverage_curve must likewise be order-invariant under tied
    # confidence scores (same two-sample tie construction as above, but
    # oriented as a confidence score rather than a failure score).
    tie_conf_a = np.array([0.9, 0.5, 0.5, 0.1])
    tie_fail_labels_a = np.array([0, 0, 1, 1])  # tied pair at 0.5: index1=correct, index2=failure
    tie_conf_b = np.array([0.9, 0.5, 0.5, 0.1])
    tie_fail_labels_b = np.array([0, 1, 0, 1])  # same tied pair, swapped order
    aurc_tie_a = metrics.aurc(tie_conf_a, tie_fail_labels_a)
    aurc_tie_b = metrics.aurc(tie_conf_b, tie_fail_labels_b)
    check(
        "AURC with tied confidence scores is invariant to the tied samples' order",
        approx(aurc_tie_a, aurc_tie_b, tol=1e-12),
        detail=f"order_a={aurc_tie_a}, order_b={aurc_tie_b}",
    )

    # ROC/PR curve endpoints sanity.
    fpr, tpr, _ = metrics.roc_curve_points(scores, labels)
    check("roc_curve_points starts at (0,0)", approx(fpr[0], 0.0) and approx(tpr[0], 0.0))
    check("roc_curve_points ends at (1,1) for perfect separation", approx(fpr[-1], 1.0) and approx(tpr[-1], 1.0))

    precision, recall, _ = metrics.pr_curve_points(scores, labels)
    check("pr_curve_points recall reaches 1.0", approx(recall[-1], 1.0))

    # ---- 2. Cross-validation against scikit-learn over random examples ----
    n_trials = 200
    max_auroc_diff = 0.0
    max_auprc_diff = 0.0
    for trial in range(n_trials):
        n_samples = rng.integers(10, 300)
        trial_scores = rng.normal(size=n_samples)
        # Correlate labels with scores somewhat, so both classes usually appear,
        # but keep it noisy so AUROC isn't trivially 0/1/0.5 every time.
        trial_labels = (trial_scores + rng.normal(scale=1.5, size=n_samples) > 0).astype(np.int64)
        if trial_labels.sum() == 0 or trial_labels.sum() == n_samples:
            continue  # skip degenerate single-class draws; covered by the explicit test above

        our_auroc = metrics.auroc(trial_scores, trial_labels)
        their_auroc = roc_auc_score(trial_labels, trial_scores)
        max_auroc_diff = max(max_auroc_diff, abs(our_auroc - their_auroc))

        our_auprc = metrics.auprc(trial_scores, trial_labels)
        their_auprc = average_precision_score(trial_labels, trial_scores)
        max_auprc_diff = max(max_auprc_diff, abs(our_auprc - their_auprc))

    check(
        f"AUROC matches sklearn.roc_auc_score over {n_trials} random trials",
        max_auroc_diff < 1e-9,
        detail=f"max_abs_diff={max_auroc_diff:.2e}",
    )
    check(
        f"AUPRC matches sklearn.average_precision_score over {n_trials} random trials",
        max_auprc_diff < 1e-9,
        detail=f"max_abs_diff={max_auprc_diff:.2e}",
    )

    print()
    if failures:
        print(f"FAILED: {len(failures)} check(s) failed: {failures}")
        return 1
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
