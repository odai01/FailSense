#!/usr/bin/env python
"""Evaluate FailSense V3 (feature-group dropout) against the full method
set built up over this project: the 4 training-free baselines (MCP,
entropy, margin, SDN confusion), ConfidNet, FailSense V1 (existing,
untouched reference), FailSense V2 (existing, untouched reference), the 3
ablation configurations (repr_only, repr_prob, prob_disagree), and V3
itself -- 11 methods total.

Does NOT modify any existing checkpoint or result file. Writes only to
results/failsense/v3/ and a new reports/failsense_v3_evaluation_summary.json.

AURC is treated as the PRIMARY metric throughout (tables are built around
it; AUROC/AUPRC are reported alongside for completeness).

Evaluation subsets: clean, seen-corruption (diagnostic_seen_corruption_val:
all + per-type), unseen-corruption (detector_val: all + per-severity).
"""
from __future__ import annotations

import datetime
import json
import platform
from typing import Dict

import _bootstrap  # noqa: F401

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from failsense import (
    baselines, config, confidnet, corruptions, detector_cache, evaluation,
    failsense_ablations, failsense_v1, failsense_v2, failsense_v3, metrics, splits,
)

RESULTS_DIR = config.PROJECT_ROOT / "results" / "failsense" / "v3"
FIGURES_DIR = RESULTS_DIR / "figures"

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
}
SEEN_CORRUPTIONS = corruptions.EXTRA_TRAIN_CORRUPTIONS


def to_failure_score(name: str, raw: np.ndarray) -> np.ndarray:
    if name in ("mcp", "margin", "confidnet"):
        return -raw
    return raw  # entropy, confusion already uncertainty-oriented; all FailSense variants output failure prob directly


def to_confidence(name: str, raw: np.ndarray) -> np.ndarray:
    if name in ("mcp", "margin", "confidnet"):
        return raw
    if name in ("entropy", "confusion"):
        return -raw
    return 1.0 - raw  # all FailSense variants


def compute_all_method_scores(cache, confusion_norm, cn_model, ablation_models, fs1_model, fs1_stats,
                               fs2_model, fs2_stats, fs3_model, fs3_stats, fs3_mean_fill, device) -> Dict[str, np.ndarray]:
    raw = baselines.compute_all_raw_scores(cache.final_logits, cache.probe1_logits, cache.probe2_logits, confusion_norm)
    with torch.no_grad():
        X3 = torch.from_numpy(cache.pooled_layer3).float().to(device)
        raw["confidnet"] = cn_model.predicted_tcp(X3).cpu().numpy()

        for name in ABLATION_NAMES:
            model, stats = ablation_models[name]
            feats = failsense_ablations.build_ablation_features(cache, name, stats)
            x_t = torch.from_numpy(feats).float().to(device)
            raw[name] = model.failure_probability(x_t).cpu().numpy()

        feats1 = failsense_v1.build_all_features(cache, fs1_stats)
        r1, p1, d1 = failsense_v1.split_features(feats1)
        r1_t, p1_t, d1_t = (torch.from_numpy(x).float().to(device) for x in (r1, p1, d1))
        raw["full_v1"] = fs1_model.failure_probability(r1_t, p1_t, d1_t).cpu().numpy()

        feats2 = failsense_v1.build_all_features(cache, fs2_stats)
        r2, p2, d2 = failsense_v1.split_features(feats2)
        r2_t, p2_t, d2_t = (torch.from_numpy(x).float().to(device) for x in (r2, p2, d2))
        baseline_logit = failsense_v2.compute_baseline_logit(cache)
        b_t = torch.from_numpy(baseline_logit).float().to(device)
        raw["v2"] = fs2_model.failure_probability(r2_t, p2_t, d2_t, b_t).cpu().numpy()

        # V3: SAME feature pipeline as V1 (FailSenseV1 class reused), NO masking at eval
        feats3 = failsense_v1.build_all_features(cache, fs3_stats)
        r3, p3, d3 = failsense_v1.split_features(feats3)
        r3_t, p3_t, d3_t = (torch.from_numpy(x).float().to(device) for x in (r3, p3, d3))
        raw["v3"] = fs3_model.failure_probability(r3_t, p3_t, d3_t).cpu().numpy()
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


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[run_failsense_v3_evaluation] device = {device}")

    fs1_model, fs1_stats = failsense_v1.load_checkpoint(device)
    fs2_model, fs2_stats = failsense_v2.load_checkpoint(device)
    fs3_model, fs3_stats, fs3_mean_fill = failsense_v3.load_checkpoint(device)
    cn_model = confidnet.load_checkpoint(device)
    ablation_models = {name: failsense_ablations.load_checkpoint(name, device) for name in ABLATION_NAMES}

    for name, (m, _) in ablation_models.items():
        assert m.num_parameters() == failsense_ablations.EXPECTED_TRAINABLE_PARAMS[name]
    assert fs1_model.num_parameters() == 6025
    assert fs2_model.num_parameters() == 6025
    assert fs3_model.num_parameters() == 6025
    print("[run_failsense_v3_evaluation] All checkpoints loaded and frozen; parameter counts verified "
          "(V1=V2=V3=6025, matching -- V3 reuses FailSenseV1's class unchanged).")

    split = splits.load_split()
    train_cache = detector_cache.load_detector_cache("detector_train")
    val_cache = detector_cache.load_detector_cache("detector_val")
    diag_cache = detector_cache.load_detector_cache("diagnostic_seen_corruption_val")
    test_id_set = set(split.test_ids.tolist())
    assert test_id_set.isdisjoint(set(val_cache.image_ids.tolist()))
    assert test_id_set.isdisjoint(set(train_cache.image_ids.tolist()))
    assert test_id_set.isdisjoint(set(diag_cache.image_ids.tolist()))
    print("[run_failsense_v3_evaluation] Split isolation re-verified (incl. diagnostic cache).")

    confusion_norm = baselines.fit_confusion_normalization(
        train_cache.final_logits, [train_cache.probe1_logits, train_cache.probe2_logits]
    )

    val_scores = compute_all_method_scores(val_cache, confusion_norm, cn_model, ablation_models,
                                            fs1_model, fs1_stats, fs2_model, fs2_stats, fs3_model, fs3_stats, fs3_mean_fill, device)
    diag_scores = compute_all_method_scores(diag_cache, confusion_norm, cn_model, ablation_models,
                                             fs1_model, fs1_stats, fs2_model, fs2_stats, fs3_model, fs3_stats, fs3_mean_fill, device)

    val_rows = []
    for subset_name in evaluation.SUBSET_NAMES:
        mask = evaluation.subset_mask(val_cache.severities, subset_name)
        val_rows.extend(evaluate_mask(val_scores, val_cache.failure_labels, mask, subset_name))

    diag_rows = []
    diag_rows.extend(evaluate_mask(diag_scores, diag_cache.failure_labels,
                                    np.ones(len(diag_cache.failure_labels), dtype=bool), "seen_corruption_all"))
    for name in SEEN_CORRUPTIONS:
        diag_rows.extend(evaluate_mask(diag_scores, diag_cache.failure_labels, corruption_mask(diag_cache, name),
                                        f"seen_corruption_{name}"))

    all_rows = val_rows + diag_rows
    df = pd.DataFrame(all_rows)
    # AURC-primary ordering: within each subset, sort ascending by AURC (lower = better)
    df["_subset_order"] = df["subset"].map({s: i for i, s in enumerate(dict.fromkeys(df["subset"]))})
    df = df.sort_values(["_subset_order", "aurc"]).drop(columns="_subset_order").reset_index(drop=True)
    csv_path = RESULTS_DIR / "v3_comparison_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"[run_failsense_v3_evaluation] Wrote {csv_path} ({len(df)} rows)")
    print(df.to_string(index=False))

    # ---- Figure: AURC by subset (primary metric), all 11 methods ----
    top_level = [("clean", val_rows), ("seen_corruption_all", diag_rows), ("corrupted_all", val_rows)]
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(3)
    width = 0.8 / len(ALL_METHODS)
    for i, name in enumerate(ALL_METHODS):
        values = [next(r["aurc"] for r in rows if r["subset"] == s) for s, rows in top_level]
        ax.bar(x + i * width, values, width=width, label=METHOD_LABELS[name], color=METHOD_COLORS[name])
    ax.set_xticks(x + width * (len(ALL_METHODS) - 1) / 2)
    ax.set_xticklabels(["Clean", "Seen corruption\n(new images)", "Unseen corruption\n(speckle_noise)"])
    ax.set_ylabel("AURC (lower = better) -- PRIMARY METRIC")
    ax.set_title("FailSense V3 vs. all prior methods: AURC by subset")
    ax.legend(fontsize=7, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "v3_aurc_by_subset.png", dpi=150)
    plt.close(fig)
    print(f"[run_failsense_v3_evaluation] Wrote figure to {FIGURES_DIR}")

    # ---- Consolidated summary ----
    training_summary = json.loads((config.REPORTS_DIR / "failsense_v3_training_summary.json").read_text())
    key_comparison_aurc = {
        "clean": {name: next(r["aurc"] for r in val_rows if r["subset"] == "clean" and r["method"] == name) for name in ALL_METHODS},
        "seen_corruption_all": {name: next(r["aurc"] for r in diag_rows if r["subset"] == "seen_corruption_all" and r["method"] == name) for name in ALL_METHODS},
        "unseen_corruption_all": {name: next(r["aurc"] for r in val_rows if r["subset"] == "corrupted_all" and r["method"] == name) for name in ALL_METHODS},
    }
    summary = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hardware": {"python_version": platform.python_version(), "torch_version": torch.__version__,
                     "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        "primary_metric": "AURC (lower is better)",
        "masking_spec": training_summary["masking_spec"],
        "masking_behavior_verification": training_summary["masking_behavior_verification"],
        "empirical_masking_rates_during_training": training_summary["empirical_masking_rates_during_training"],
        "hyperparameters": training_summary["hyperparameters"],
        "architecture": training_summary["architecture"],
        "training_result": training_summary["training_result"],
        "reload_verification": training_summary["reload_verification"],
        "key_aurc_comparison": key_comparison_aurc,
        "results_files": {"comparison_csv": str(csv_path), "figures_dir": str(FIGURES_DIR)},
    }
    out_path = config.REPORTS_DIR / "failsense_v3_evaluation_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"[run_failsense_v3_evaluation] Wrote {out_path}")
    print("\n[run_failsense_v3_evaluation] Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
