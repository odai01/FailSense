"""Reusable failure-detection metrics: AUROC, AUPRC, AURC, plus curve helpers for plotting.

Convention used throughout this module (stated once, applied consistently):
  - For AUROC / AUPRC: ``labels`` is a binary array where 1 = FAILURE
    (the positive class, per instructions) and 0 = correct prediction.
    ``scores`` must be oriented so that HIGHER = MORE LIKELY TO FAIL. Use
    :func:`failsense.baselines.to_failure_score` to convert any of the
    four baselines (MCP, entropy, margin, confusion) to this orientation
    before calling these functions.
  - For AURC / risk-coverage: ``confidence`` must be oriented so that
    HIGHER = MORE CONFIDENT (the opposite convention -- this is the
    standard selective-classification convention from Geifman & El-Yaniv
    2017 / the FD-Shifts paper). Use
    :func:`failsense.baselines.to_confidence` for this one.

Implemented from scratch (rank-sum AUROC, step-function AUPRC, trapezoidal
AURC over the risk-coverage curve) rather than wrapping a library, per
instructions; cross-validated against scikit-learn in
``scripts/test_metrics.py`` as an independent correctness check, not as
the implementation itself.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.stats import rankdata


def _validate_binary_labels(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    uniq = set(np.unique(labels).tolist())
    if not uniq.issubset({0, 1}):
        raise ValueError(f"labels must be binary (0/1), got unique values {uniq}")
    return labels.astype(np.int64)


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUROC via the rank-sum (Mann-Whitney U) identity, with average ranks for ties.

    ``labels``: 1 = positive (failure). ``scores``: higher = more likely
    positive. Returns NaN if either class is entirely absent (AUROC is
    undefined in that case).
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = _validate_binary_labels(labels)
    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    ranks = rankdata(scores, method="average")  # ascending; ties get the average rank
    sum_ranks_pos = float(np.sum(ranks[labels == 1]))
    # P(score_pos > score_neg) + 0.5 * P(tie), the rank-sum/Mann-Whitney-U identity:
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def auprc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Average precision (step-function AUPRC, no interpolation), positive = failure.

    Matches sklearn.metrics.average_precision_score's definition:
    AP = sum_n (R_n - R_{n-1}) * P_n, evaluated at each DISTINCT score
    value in descending order, with tied scores grouped into a single
    step (precision/recall are only recorded once a whole tied block has
    been processed, using that block's cumulative totals).

    TIE CONVENTION (explicit, required by review): a naive per-SAMPLE
    cumulative sum (evaluating precision/recall at every individual
    position, rather than only at distinct-score boundaries) is NOT
    order-invariant when ties are present -- which internal ordering a
    stable sort happens to assign to tied positive/negative samples would
    silently change the result. Grouping by distinct score value (as done
    below, and as scikit-learn's average_precision_score does) makes the
    result depend only on the (scores, labels) multiset, never on input
    order. Validated in scripts/test_metrics.py with explicit tied-score
    and reordered-sample cases, plus 200 random-trial cross-checks against
    sklearn.metrics.average_precision_score.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = _validate_binary_labels(labels)
    n_pos = int(np.sum(labels == 1))
    if n_pos == 0:
        # EDGE-CASE CONVENTION (differs from sklearn, deliberately): with
        # zero failures in a subset, recall = TP/0 is genuinely undefined.
        # scikit-learn special-cases this to return 0.0 (by defining
        # recall=1 at every threshold); we instead return NaN, since for
        # failure-detection reporting "there was nothing to detect in this
        # subset" should read as undefined, not as a detector score of 0.
        # (The symmetric all-positive case, n_pos == len(labels), is NOT
        # undefined -- precision is trivially 1.0 throughout since there
        # are no negatives to misrank -- so AP=1.0 is returned normally
        # below, matching sklearn.)
        return float("nan")

    order = np.argsort(-scores, kind="mergesort")  # descending; stable, but see tie note above
    sorted_scores = scores[order]
    sorted_labels = labels[order]

    tp_cum = np.cumsum(sorted_labels == 1)
    fp_cum = np.cumsum(sorted_labels == 0)

    # Keep only the index at the END of each distinct-score block -- by
    # that point the whole tied group's TP/FP counts are included
    # regardless of the group's internal (arbitrary) order, which is what
    # makes this order-invariant.
    distinct = np.where(np.diff(sorted_scores) != 0)[0]
    keep = np.concatenate((distinct, [len(sorted_scores) - 1]))

    precision = tp_cum[keep] / (tp_cum[keep] + fp_cum[keep])
    recall = tp_cum[keep] / n_pos

    recall_prev = np.concatenate(([0.0], recall[:-1]))
    recall_increment = recall - recall_prev
    ap = float(np.sum(recall_increment * precision))
    return ap


def risk_coverage_curve(confidence: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Risk-coverage curve per Geifman & El-Yaniv (2017) / FD-Shifts Eq. 31-32.

    ``confidence``: higher = more confident (accepted first). ``labels``:
    1 = failure (error), 0 = correct. Coverage sweeps up to 1.0 by
    accepting the most-confident samples first; risk(coverage) is the
    error rate among accepted samples at that coverage level.

    TIE CONVENTION (explicit, required by review -- verified against
    FD-Shifts directly): FD-Shifts defines the threshold list as "the
    unique values of the ... ranking of all CSF values" (i.e. of
    confidence scores) -- ties are therefore accepted/rejected TOGETHER,
    as a single coverage step, not as separate sub-steps with an
    arbitrary internal order. A naive per-SAMPLE sweep (evaluating risk
    after each individual sample within a tied block, in whatever order a
    stable sort happens to place them) is NOT order-invariant and does
    NOT match this definition: the resulting curve -- and the AURC area
    under it -- would silently depend on tie-breaking order whenever two
    samples share an identical confidence value. Grouping by distinct
    confidence value, as done below, reproduces FD-Shifts' definition
    exactly and makes the result depend only on the (confidence, labels)
    multiset. Validated in scripts/test_metrics.py with an explicit tied-
    confidence test case.

    Returns (coverage, risk), one point per DISTINCT confidence value
    (<= N points), in ascending coverage order.
    """
    confidence = np.asarray(confidence, dtype=np.float64)
    labels = _validate_binary_labels(labels)
    n = len(labels)
    order = np.argsort(-confidence, kind="mergesort")  # most confident first; see tie note above
    sorted_confidence = confidence[order]
    sorted_labels = labels[order]

    cum_errors = np.cumsum(sorted_labels == 1)
    cum_count = np.arange(1, n + 1)

    distinct = np.where(np.diff(sorted_confidence) != 0)[0]
    keep = np.concatenate((distinct, [n - 1]))

    coverage = cum_count[keep] / n
    risk = cum_errors[keep] / cum_count[keep]
    return coverage, risk


def aurc(confidence: np.ndarray, labels: np.ndarray) -> float:
    """Area under the risk-coverage curve (trapezoidal), per FD-Shifts Eq. 31.

    ``confidence``: higher = more confident. ``labels``: 1 = failure.
    """
    coverage, risk = risk_coverage_curve(confidence, labels)
    coverage_prev = np.concatenate(([0.0], coverage[:-1]))
    # Risk at coverage=0 is vacuously 0 (no samples accepted yet, so no
    # errors among them) -- NOT risk[0] (the risk once the single
    # most-confident sample has already been accepted). Anchoring the first
    # trapezoid at (0, 0) rather than (0, risk[0]) is what makes AURC=0
    # exactly when there are zero failures in the whole set, and otherwise
    # correctly charges the curve for every failure's contribution,
    # including the very first accepted sample if it happens to be one.
    risk_prev = np.concatenate(([0.0], risk[:-1]))
    area = np.sum((coverage - coverage_prev) * (risk + risk_prev) / 2.0)
    return float(area)


def roc_curve_points(scores: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ROC curve coordinates (FPR, TPR, thresholds), positive = failure (label 1).

    Thresholds are the distinct scores in descending order (plus +inf as
    the (0,0) anchor); at each threshold, predict positive iff score >=
    threshold.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = _validate_binary_labels(labels)
    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == 0))

    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]

    tp_cum = np.cumsum(sorted_labels == 1)
    fp_cum = np.cumsum(sorted_labels == 0)

    # Keep only the last index at each distinct score value (so ties are
    # grouped), then prepend the (0,0) point.
    distinct = np.where(np.diff(sorted_scores) != 0)[0]
    keep = np.concatenate((distinct, [len(sorted_scores) - 1]))

    tpr = tp_cum[keep] / n_pos if n_pos > 0 else np.zeros_like(keep, dtype=np.float64)
    fpr = fp_cum[keep] / n_neg if n_neg > 0 else np.zeros_like(keep, dtype=np.float64)
    thresholds = sorted_scores[keep]

    tpr = np.concatenate(([0.0], tpr))
    fpr = np.concatenate(([0.0], fpr))
    thresholds = np.concatenate(([np.inf], thresholds))
    return fpr, tpr, thresholds


def pr_curve_points(scores: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precision-recall curve coordinates (precision, recall, thresholds), positive = failure."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = _validate_binary_labels(labels)
    n_pos = int(np.sum(labels == 1))

    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]

    tp_cum = np.cumsum(sorted_labels == 1)
    fp_cum = np.cumsum(sorted_labels == 0)
    precision = tp_cum / (tp_cum + fp_cum)
    recall = tp_cum / n_pos if n_pos > 0 else np.zeros_like(tp_cum, dtype=np.float64)

    distinct = np.where(np.diff(sorted_scores) != 0)[0]
    keep = np.concatenate((distinct, [len(sorted_scores) - 1]))
    return precision[keep], recall[keep], sorted_scores[keep]
