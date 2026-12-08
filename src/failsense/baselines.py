"""Four failure-detection confidence-scoring functions (CSFs), per their
established definitions in the literature, plus a single explicit
orientation convention so callers never have to guess a sign.

Established definitions used:
  - MCP (Maximum Class Probability): Hendrycks & Gimpel (2017); the
    baseline confidence score throughout ConfidNet, FD-Shifts, etc.
    MCP(x) = max_k softmax(logits(x))_k
  - Predictive entropy: standard Shannon entropy of the softmax
    distribution, H(x) = -sum_k p_k log(p_k). An uncertainty measure.
  - Prediction margin: top-1 minus top-2 softmax probability (Geifman &
    El-Yaniv and others). A confidence measure.
  - SDN confusion score: Kaya, Hong & Dumitras (2019), "Shallow-Deep
    Networks". confusion(x) = z-normalize( sum_i ||softmax(final(x)) -
    softmax(IC_i(x))||_1 ), where IC_i ranges over the available
    Internal Classifiers and z-normalization uses the TRAINING set's
    mean/std of the raw (pre-normalization) sum.

    LIMITATION (flagged explicitly, not silently): the original paper
    computes this sum over several internal classifiers (e.g. 6, placed
    at 15/30/45/60/75/90% depth). FailSense currently has exactly TWO
    trained probes (layer1, layer2) -- layer3 was intentionally not
    probed. The confusion score here is therefore the same established
    formula applied with only 2 ICs, which gives it less averaging/
    statistical power than the original paper's 6-IC version. This is a
    direct, approved-scope consequence of the prior probe-training step,
    not a new modeling choice made here.

Orientation convention (see also failsense.metrics' module docstring):
  - "confidence" scores: higher = more confident (MCP, margin).
  - "uncertainty" scores: higher = more uncertain (entropy, confusion).
  `to_confidence` / `to_failure_score` convert either kind to a single
  common orientation for use with failsense.metrics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal

import numpy as np

BaselineName = Literal["mcp", "entropy", "margin", "confusion"]

ORIENTATION: Dict[str, str] = {
    "mcp": "confidence",
    "entropy": "uncertainty",
    "margin": "confidence",
    "confusion": "uncertainty",
}


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis."""
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(logits)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def mcp_score(final_logits: np.ndarray) -> np.ndarray:
    """Maximum Class Probability (Hendrycks & Gimpel, 2017). Confidence: higher = more confident."""
    probs = _softmax(final_logits)
    return np.max(probs, axis=-1)


def entropy_score(final_logits: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Predictive (Shannon) entropy of the softmax distribution. Uncertainty: higher = more uncertain."""
    probs = _softmax(final_logits)
    return -np.sum(probs * np.log(probs + eps), axis=-1)


def margin_score(final_logits: np.ndarray) -> np.ndarray:
    """Top-1 minus top-2 softmax probability. Confidence: higher = more confident."""
    probs = _softmax(final_logits)
    sorted_probs = np.sort(probs, axis=-1)
    return sorted_probs[..., -1] - sorted_probs[..., -2]


@dataclass
class ConfusionNormalization:
    """z-normalization constants for the SDN confusion score, fit on training data only."""

    mean: float
    std: float


def raw_confusion_sum(final_logits: np.ndarray, probe_logits_list) -> np.ndarray:
    """Sum of L1 distances between the final softmax and each available IC's
    softmax (Kaya et al., 2019), BEFORE z-normalization. One term per probe
    in ``probe_logits_list`` (here: layer1, layer2).
    """
    final_probs = _softmax(final_logits)
    total = np.zeros(final_logits.shape[0], dtype=np.float64)
    for probe_logits in probe_logits_list:
        ic_probs = _softmax(probe_logits)
        total += np.sum(np.abs(final_probs - ic_probs), axis=-1)
    return total


def fit_confusion_normalization(final_logits: np.ndarray, probe_logits_list) -> ConfusionNormalization:
    """Fit the z-normalization mean/std EXCLUSIVELY on the given (training) data."""
    raw = raw_confusion_sum(final_logits, probe_logits_list)
    return ConfusionNormalization(mean=float(np.mean(raw)), std=float(np.std(raw)))


def confusion_score(final_logits: np.ndarray, probe_logits_list, norm: ConfusionNormalization) -> np.ndarray:
    """z-normalized SDN confusion score, using externally-fit (training-only) norm stats.

    Uncertainty: higher = more internal disagreement = more likely to fail.
    """
    raw = raw_confusion_sum(final_logits, probe_logits_list)
    std = norm.std if norm.std > 0 else 1.0  # guard against a degenerate all-identical training set
    return (raw - norm.mean) / std


def compute_all_raw_scores(
    final_logits: np.ndarray, probe1_logits: np.ndarray, probe2_logits: np.ndarray, confusion_norm: ConfusionNormalization
) -> Dict[str, np.ndarray]:
    """Compute all four baselines' raw (natively-oriented) scores in one call."""
    return {
        "mcp": mcp_score(final_logits),
        "entropy": entropy_score(final_logits),
        "margin": margin_score(final_logits),
        "confusion": confusion_score(final_logits, [probe1_logits, probe2_logits], confusion_norm),
    }


def to_confidence(name: str, raw_score: np.ndarray) -> np.ndarray:
    """Convert any baseline's raw score to the "higher = more confident" orientation (for AURC)."""
    return raw_score if ORIENTATION[name] == "confidence" else -raw_score


def to_failure_score(name: str, raw_score: np.ndarray) -> np.ndarray:
    """Convert any baseline's raw score to the "higher = more likely to fail" orientation (for AUROC/AUPRC)."""
    return -raw_score if ORIENTATION[name] == "confidence" else raw_score
