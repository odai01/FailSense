"""Plotting helpers for baseline comparison: ROC, PR, risk-coverage curves,
and a cross-subset metric comparison chart. Matplotlib only (Agg backend,
safe for a headless SLURM/login-node environment).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import baselines, metrics
from .evaluation import SubsetResult

BASELINE_LABELS = {"mcp": "MCP", "entropy": "Entropy", "margin": "Margin", "confusion": "SDN Confusion"}
BASELINE_COLORS = {"mcp": "#1f77b4", "entropy": "#ff7f0e", "margin": "#2ca02c", "confusion": "#d62728"}


def plot_roc_curves(raw_scores: Dict[str, np.ndarray], failure_labels: np.ndarray, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, raw in raw_scores.items():
        fscore = baselines.to_failure_score(name, raw)
        fpr, tpr, _ = metrics.roc_curve_points(fscore, failure_labels)
        auc = metrics.auroc(fscore, failure_labels)
        ax.plot(fpr, tpr, label=f"{BASELINE_LABELS[name]} (AUROC={auc:.3f})", color=BASELINE_COLORS[name])
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC (failure = positive) -- {title}")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pr_curves(raw_scores: Dict[str, np.ndarray], failure_labels: np.ndarray, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, raw in raw_scores.items():
        fscore = baselines.to_failure_score(name, raw)
        precision, recall, _ = metrics.pr_curve_points(fscore, failure_labels)
        ap = metrics.auprc(fscore, failure_labels)
        ax.plot(recall, precision, label=f"{BASELINE_LABELS[name]} (AUPRC={ap:.3f})", color=BASELINE_COLORS[name])
    base_rate = float(np.mean(failure_labels))
    ax.axhline(base_rate, linestyle="--", color="gray", linewidth=1, label=f"chance ({base_rate:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall (failure = positive) -- {title}")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_risk_coverage_curves(
    raw_scores: Dict[str, np.ndarray], failure_labels: np.ndarray, title: str, out_path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, raw in raw_scores.items():
        conf = baselines.to_confidence(name, raw)
        coverage, risk = metrics.risk_coverage_curve(conf, failure_labels)
        area = metrics.aurc(conf, failure_labels)
        ax.plot(coverage, risk, label=f"{BASELINE_LABELS[name]} (AURC={area:.4f})", color=BASELINE_COLORS[name])
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Risk (selective error rate)")
    ax.set_title(f"Risk-Coverage -- {title}")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_metric_comparison_across_subsets(
    subset_results: List[SubsetResult], metric_name: str, out_path: Path
) -> None:
    """Grouped bar chart: one group per subset, one bar per baseline, for a
    single metric (``metric_name`` in {"auroc", "auprc", "aurc"})."""
    subset_names = [r.subset_name for r in subset_results]
    baseline_names = list(BASELINE_LABELS.keys())

    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.8 / len(baseline_names)
    x = np.arange(len(subset_names))
    for i, bname in enumerate(baseline_names):
        values = [r.baseline_metrics[bname][metric_name] for r in subset_results]
        ax.bar(x + i * width, values, width=width, label=BASELINE_LABELS[bname], color=BASELINE_COLORS[bname])
    ax.set_xticks(x + width * (len(baseline_names) - 1) / 2)
    ax.set_xticklabels(subset_names, rotation=30, ha="right")
    ax.set_ylabel(metric_name.upper())
    ax.set_title(f"{metric_name.upper()} by subset and baseline")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
