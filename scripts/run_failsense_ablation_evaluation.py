#!/usr/bin/env python
"""Evaluate the 3 newly-trained FailSense ablation configurations
(repr_only, repr_prob, prob_disagree) against FailSense V1 itself ("full",
148-dim, the existing reference -- loaded from its ORIGINAL, untouched
checkpoint, not retrained) plus MCP and ConfidNet as reference baselines.

Does NOT modify FailSense V1's or V2's checkpoints/results, does NOT
access the final test set. Writes only to results/failsense/ablation/ and
a new reports/failsense_ablation_evaluation_summary.json.

Evaluation subsets:
  - clean                          (detector_val, severity==0)
  - seen-corruption                (diagnostic_seen_corruption_val: all + per-type)
  - unseen-corruption               (detector_val, severity>0: all + per-severity)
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

from failsense import baselines, config, confidnet, corruptions, detector_cache, evaluation, failsense_ablations, failsense_v1, metrics, splits

RESULTS_DIR = config.PROJECT_ROOT / "results" / "failsense" / "ablation"
FIGURES_DIR = RESULTS_DIR / "figures"

ABLATION_NAMES = failsense_ablations.ABLATION_CONFIG_NAMES  # ("repr_only", "repr_prob", "prob_disagree")
ALL_METHODS = ("mcp", "confidnet") + ABLATION_NAMES + ("full_v1",)
METHOD_LABELS = {
    "mcp": "MCP", "confidnet": "ConfidNet",
    "repr_only": "Repr-only (64d)", "repr_prob": "Repr+Prob (142d)",
    "prob_disagree": "Prob+Disagree (36d)", "full_v1": "Full FailSense V1 (148d)",
}
METHOD_COLORS = {
    "mcp": "#999999", "confidnet": "#9467bd",
    "repr_only": "#1f77b4", "repr_prob": "#2ca02c", "prob_disagree": "#ff7f0e", "full_v1": "#17becf",
}
SEEN_CORRUPTIONS = corruptions.EXTRA_TRAIN_CORRUPTIONS  # (gaussian_blur, saturate, spatter)

PARAM_COUNTS = dict(failsense_ablations.EXPECTED_TRAINABLE_PARAMS)
PARAM_COUNTS["full_v1"] = 6025


def to_failure_score(name: str, raw: np.ndarray) -> np.ndarray:
    if name in ("mcp", "confidnet"):
        return -raw
    return raw  # ablation configs + full_v1 output failure probability directly


def to_confidence(name: str, raw: np.ndarray) -> np.ndarray:
    if name in ("mcp", "confidnet"):
        return raw
    return 1.0 - raw


def compute_all_method_scores(cache, confusion_norm, cn_model, ablation_models, fs1_model, fs1_stats, device) -> Dict[str, np.ndarray]:
    raw: Dict[str, np.ndarray] = {}
    raw["mcp"] = baselines.mcp_score(cache.final_logits)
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
    print(f"[run_failsense_ablation_evaluation] device = {device}")

    # ---- Load all frozen artifacts ----
    fs1_model, fs1_stats = failsense_v1.load_checkpoint(device)  # EXISTING, untouched V1 reference
    cn_model = confidnet.load_checkpoint(device)
    ablation_models = {}
    for name in ABLATION_NAMES:
        model, stats = failsense_ablations.load_checkpoint(name, device)
        ablation_models[name] = (model, stats)
        print(f"[run_failsense_ablation_evaluation] Loaded ablation '{name}': "
              f"{model.num_parameters()} params (expected {PARAM_COUNTS[name]})")
        assert model.num_parameters() == PARAM_COUNTS[name]
    print(f"[run_failsense_ablation_evaluation] FailSense V1 reference: {fs1_model.num_parameters()} params "
          f"(expected {PARAM_COUNTS['full_v1']})")
    assert fs1_model.num_parameters() == PARAM_COUNTS["full_v1"]

    split = splits.load_split()
    train_cache = detector_cache.load_detector_cache("detector_train")
    val_cache = detector_cache.load_detector_cache("detector_val")
    diag_cache = detector_cache.load_detector_cache("diagnostic_seen_corruption_val")
    test_id_set = set(split.test_ids.tolist())
    assert test_id_set.isdisjoint(set(val_cache.image_ids.tolist()))
    assert test_id_set.isdisjoint(set(train_cache.image_ids.tolist()))
    assert test_id_set.isdisjoint(set(diag_cache.image_ids.tolist()))
    print("[run_failsense_ablation_evaluation] Split isolation re-verified (incl. diagnostic cache).")

    confusion_norm = baselines.fit_confusion_normalization(
        train_cache.final_logits, [train_cache.probe1_logits, train_cache.probe2_logits]
    )  # unused by ALL_METHODS here, computed only for API parity with other eval scripts; kept for clarity

    val_scores = compute_all_method_scores(val_cache, confusion_norm, cn_model, ablation_models, fs1_model, fs1_stats, device)
    diag_scores = compute_all_method_scores(diag_cache, confusion_norm, cn_model, ablation_models, fs1_model, fs1_stats, device)

    # =========================================================================
    # Comparison table: clean + unseen-corruption (val cache, incl. severities)
    # =========================================================================
    val_rows = []
    for subset_name in evaluation.SUBSET_NAMES:  # clean, corrupted_all, severity_1..5
        mask = evaluation.subset_mask(val_cache.severities, subset_name)
        val_rows.extend(evaluate_mask(val_scores, val_cache.failure_labels, mask, subset_name))

    # Seen-corruption (diagnostic cache: all + per-type)
    diag_rows = []
    diag_rows.extend(evaluate_mask(diag_scores, diag_cache.failure_labels,
                                    np.ones(len(diag_cache.failure_labels), dtype=bool), "seen_corruption_all"))
    for name in SEEN_CORRUPTIONS:
        diag_rows.extend(evaluate_mask(diag_scores, diag_cache.failure_labels, corruption_mask(diag_cache, name),
                                        f"seen_corruption_{name}"))

    all_rows = val_rows + diag_rows
    df = pd.DataFrame(all_rows)
    csv_path = RESULTS_DIR / "ablation_comparison_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"[run_failsense_ablation_evaluation] Wrote {csv_path} ({len(df)} rows)")
    print(df.to_string(index=False))

    # ---- Parameter counts table ----
    param_df = pd.DataFrame(
        [{"config": name, "label": METHOD_LABELS[name], "feature_dim": {
            "repr_only": 64, "repr_prob": 142, "prob_disagree": 36, "full_v1": 148,
        }.get(name), "trainable_parameters": PARAM_COUNTS[name]}
         for name in ABLATION_NAMES + ("full_v1",)]
    )
    param_csv = RESULTS_DIR / "ablation_parameter_counts.csv"
    param_df.to_csv(param_csv, index=False)
    print(f"[run_failsense_ablation_evaluation] Wrote {param_csv}")
    print(param_df.to_string(index=False))

    # =========================================================================
    # Figures
    # =========================================================================
    compare_methods = ABLATION_NAMES + ("full_v1",) + ("mcp", "confidnet")
    top_level_subsets = [("clean", val_rows, "clean"), ("seen_corruption_all", diag_rows, "seen_corruption_all"),
                          ("corrupted_all", val_rows, "corrupted_all")]
    subset_labels = {"clean": "Clean", "seen_corruption_all": "Seen corruption\n(new images)",
                      "corrupted_all": "Unseen corruption\n(speckle_noise)"}

    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(3)
    width = 0.8 / len(compare_methods)
    for i, name in enumerate(compare_methods):
        values = []
        for subset_key, rows, _ in top_level_subsets:
            row = next(r for r in rows if r["subset"] == subset_key and r["method"] == name)
            values.append(row["auroc"])
        ax.bar(x + i * width, values, width=width, label=METHOD_LABELS[name], color=METHOD_COLORS.get(name, "#333333"))
    ax.set_xticks(x + width * (len(compare_methods) - 1) / 2)
    ax.set_xticklabels([subset_labels[k] for k, _, _ in top_level_subsets])
    ax.set_ylabel("AUROC")
    ax.set_title("FailSense ablation: AUROC by subset")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "ablation_auroc_by_subset.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    unseen_auroc = {}
    for name in ABLATION_NAMES + ("full_v1",):
        row = next(r for r in val_rows if r["subset"] == "corrupted_all" and r["method"] == name)
        unseen_auroc[name] = row["auroc"]
    xs = [PARAM_COUNTS[name] for name in ABLATION_NAMES + ("full_v1",)]
    ys = [unseen_auroc[name] for name in ABLATION_NAMES + ("full_v1",)]
    for name, xv, yv in zip(ABLATION_NAMES + ("full_v1",), xs, ys):
        ax.scatter(xv, yv, s=120, color=METHOD_COLORS[name], label=METHOD_LABELS[name], zorder=3)
        ax.annotate(METHOD_LABELS[name], (xv, yv), textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set_xlabel("Trainable parameters")
    ax.set_ylabel("AUROC (unseen-corruption, corrupted_all)")
    ax.set_title("Capacity vs. unseen-corruption AUROC\n(NOTE: param counts differ by design -- see caption)")
    fig.text(0.01, 0.01, "Caveat: configs differ in BOTH feature content and parameter count (1,385-6,025); "
                          "this plot cannot isolate one cause from the other.", fontsize=7, color="#555555")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "ablation_params_vs_auroc.png", dpi=150)
    plt.close(fig)
    print(f"[run_failsense_ablation_evaluation] Wrote figures to {FIGURES_DIR}")

    # =========================================================================
    # Consolidated summary
    # =========================================================================
    training_summaries = {}
    for name in ABLATION_NAMES:
        p = config.REPORTS_DIR / f"failsense_ablation_{name}_training_summary.json"
        training_summaries[name] = json.loads(p.read_text())

    key_comparison = {
        "clean_auroc": {name: next(r["auroc"] for r in val_rows if r["subset"] == "clean" and r["method"] == name) for name in ALL_METHODS},
        "seen_corruption_all_auroc": {name: next(r["auroc"] for r in diag_rows if r["subset"] == "seen_corruption_all" and r["method"] == name) for name in ALL_METHODS},
        "unseen_corruption_all_auroc": {name: next(r["auroc"] for r in val_rows if r["subset"] == "corrupted_all" and r["method"] == name) for name in ALL_METHODS},
    }

    summary = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hardware": {"python_version": platform.python_version(), "torch_version": torch.__version__,
                     "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        "parameter_count_caveat": (
            "The 4 FailSense configurations (repr_only=3169, repr_prob=5713, prob_disagree=1385, "
            "full_v1=6025 trainable params) differ by up to 4.3x in parameter count because each present "
            "branch is kept architecturally identical to V1's corresponding branch rather than capacity-"
            "equalized. Any performance difference between the smallest (prob_disagree) and largest "
            "(full_v1) configurations reflects BOTH feature content and capacity -- this is an accepted, "
            "explicitly documented limitation of this ablation design, not an oversight."
        ),
        "ablation_configs": {name: failsense_ablations.ABLATION_CONFIGS[name] for name in ABLATION_NAMES},
        "parameter_counts": PARAM_COUNTS,
        "training_results": {name: training_summaries[name]["training_result"] for name in ABLATION_NAMES},
        "training_curves": {name: training_summaries[name]["training_curve"] for name in ABLATION_NAMES},
        "key_auroc_comparison": key_comparison,
        "results_files": {
            "comparison_csv": str(csv_path), "parameter_counts_csv": str(param_csv),
            "figures_dir": str(FIGURES_DIR),
        },
    }
    out_path = config.REPORTS_DIR / "failsense_ablation_evaluation_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"[run_failsense_ablation_evaluation] Wrote {out_path}")
    print("\n[run_failsense_ablation_evaluation] Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
