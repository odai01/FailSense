"""Subset definitions and per-subset metric computation for baseline evaluation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from . import baselines, metrics

SUBSET_NAMES: List[str] = [
    "clean",
    "corrupted_all",
    "severity_1",
    "severity_2",
    "severity_3",
    "severity_4",
    "severity_5",
]


def subset_mask(severities: np.ndarray, subset_name: str) -> np.ndarray:
    if subset_name == "clean":
        return severities == 0
    if subset_name == "corrupted_all":
        return severities > 0
    if subset_name.startswith("severity_"):
        sev = int(subset_name.split("_")[1])
        return severities == sev
    raise ValueError(f"Unknown subset name: {subset_name!r}")


@dataclass
class SubsetResult:
    subset_name: str
    num_samples: int
    accuracy_percent: float
    failure_rate_percent: float
    baseline_metrics: Dict[str, Dict[str, float]]  # baseline_name -> {auroc, auprc, aurc}


def evaluate_subset(
    subset_name: str,
    failure_labels: np.ndarray,
    raw_scores: Dict[str, np.ndarray],
) -> SubsetResult:
    n = int(len(failure_labels))
    acc = 100.0 * (1.0 - float(np.mean(failure_labels)))
    fail_rate = 100.0 * float(np.mean(failure_labels))

    baseline_metrics = {}
    for name, raw in raw_scores.items():
        fscore = baselines.to_failure_score(name, raw)
        conf = baselines.to_confidence(name, raw)
        baseline_metrics[name] = {
            "auroc": metrics.auroc(fscore, failure_labels),
            "auprc": metrics.auprc(fscore, failure_labels),
            "aurc": metrics.aurc(conf, failure_labels),
        }
    return SubsetResult(
        subset_name=subset_name,
        num_samples=n,
        accuracy_percent=acc,
        failure_rate_percent=fail_rate,
        baseline_metrics=baseline_metrics,
    )


def evaluate_all_subsets(
    severities: np.ndarray,
    failure_labels: np.ndarray,
    raw_scores: Dict[str, np.ndarray],
) -> List[SubsetResult]:
    results = []
    for subset_name in SUBSET_NAMES:
        mask = subset_mask(severities, subset_name)
        if int(mask.sum()) == 0:
            continue
        results.append(
            evaluate_subset(
                subset_name,
                failure_labels[mask],
                {name: raw[mask] for name, raw in raw_scores.items()},
            )
        )
    return results
