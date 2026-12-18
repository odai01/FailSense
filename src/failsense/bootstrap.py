"""Paired, image-ID-clustered bootstrap confidence intervals.

Final-test evaluation subsets reuse the SAME 3,000 reserved image IDs many
times over (up to 75x in the unseen-corruption subset: 15 corruption types
x 5 severities). A naive row-level bootstrap would resample rows as if they
were independent, which pseudo-replicates -- the same underlying image's
difficulty correlates strongly across its many corrupted variants, so the
true between-image variance would be understated.

This module resamples at the IMAGE-ID level instead: each bootstrap
iteration draws image IDs with replacement, and includes ALL rows
belonging to each drawn ID (duplicated whenever that ID is drawn more than
once). This is a standard cluster/block bootstrap for repeated-measures
data, with the image ID as the cluster.

"Paired": every method being compared is scored on the exact same
per-iteration resampled row-index array (the same drawn image IDs), so the
per-iteration difference between two methods' metric values is a valid
paired comparison, not the difference of two independently-constructed
intervals.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Sequence

import numpy as np


@dataclass
class BootstrapCI:
    point_estimate: float
    ci_lower: float
    ci_upper: float
    bootstrap_mean: float
    bootstrap_std: float
    n_iterations: int
    alpha: float


def build_id_to_row_indices(image_ids: np.ndarray) -> Dict[int, np.ndarray]:
    """Maps each distinct image ID to the array of row indices (into the
    original, un-resampled per-row arrays) that carry that ID.
    """
    image_ids = np.asarray(image_ids)
    order = np.argsort(image_ids, kind="mergesort")
    sorted_ids = image_ids[order]
    unique_ids, start_idx = np.unique(sorted_ids, return_index=True)
    groups = np.split(order, start_idx[1:])
    return {int(uid): grp for uid, grp in zip(unique_ids, groups)}


def generate_resample_row_indices(
    id_to_rows: Dict[int, np.ndarray],
    unique_ids: Sequence[int],
    B: int,
    seed: int,
) -> list:
    """Pre-generates the B resampled row-index arrays ONCE, so every metric
    function evaluated against this bootstrap (possibly for several
    methods, several metrics) reuses the identical per-iteration draw --
    required for validity of paired (same-iteration) differences.
    """
    unique_ids_arr = np.asarray(sorted(int(i) for i in unique_ids))
    n_ids = len(unique_ids_arr)
    rng = np.random.default_rng(seed)
    resamples = []
    for _ in range(B):
        drawn = rng.choice(unique_ids_arr, size=n_ids, replace=True)
        row_idx = np.concatenate([id_to_rows[int(i)] for i in drawn])
        resamples.append(row_idx)
    return resamples


def bootstrap_metric_series(
    resamples: list,
    metric_fn: Callable[[np.ndarray], float],
) -> np.ndarray:
    """Applies ``metric_fn(row_indices) -> float`` to each pre-generated
    resample, returning an array of shape (B,).
    """
    out = np.empty(len(resamples), dtype=np.float64)
    for b, row_idx in enumerate(resamples):
        out[b] = metric_fn(row_idx)
    return out


def percentile_ci(values: np.ndarray, point_estimate: float, alpha: float = 0.05) -> BootstrapCI:
    finite = values[np.isfinite(values)]
    lo = float(np.percentile(finite, 100 * (alpha / 2))) if len(finite) > 0 else float("nan")
    hi = float(np.percentile(finite, 100 * (1 - alpha / 2))) if len(finite) > 0 else float("nan")
    return BootstrapCI(
        point_estimate=float(point_estimate),
        ci_lower=lo,
        ci_upper=hi,
        bootstrap_mean=float(np.mean(finite)) if len(finite) > 0 else float("nan"),
        bootstrap_std=float(np.std(finite)) if len(finite) > 0 else float("nan"),
        n_iterations=int(len(finite)),
        alpha=alpha,
    )
