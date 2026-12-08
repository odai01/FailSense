#!/usr/bin/env python
"""Investigate the SDN confusion score's AUROC inversion under corruption,
using ONLY the existing detector_train/detector_val caches (no new
extraction, no retraining, no GPU). This is a diagnostic/analysis script,
not a baseline-evaluation script: nothing here changes
failsense.baselines' canonical orientation or the official
results/baselines/* artifacts.

Analyzes, for both train and val caches, separately for clean/corrupted:
  - probe1/probe2 standalone top-1 accuracy
  - the two disagreement components (final-vs-probe1, final-vs-probe2)
    and their sum/z-score, as distributions for correct vs incorrect
    final predictions
  - agreement rate between each probe's prediction and the final
    prediction, split by correct/incorrect
  - correlation between the (z-normalized) confusion score and MCP
    (final-layer confidence)
  - the REVERSED-direction confusion AUROC, reported as a diagnostic
    magnitude only (see module docstring)
"""
from __future__ import annotations

import datetime
import json
import sys
from typing import Dict

import _bootstrap  # noqa: F401

import numpy as np
from scipy.stats import pearsonr

from failsense import baselines, config, detector_cache, metrics


def softmax(logits: np.ndarray) -> np.ndarray:
    return baselines._softmax(logits)


def analyze_pool(pool_name: str, norm: baselines.ConfusionNormalization) -> Dict:
    cache = detector_cache.load_detector_cache(pool_name)
    final_preds = np.argmax(cache.final_logits, axis=1)
    probe1_preds = np.argmax(cache.probe1_logits, axis=1)
    probe2_preds = np.argmax(cache.probe2_logits, axis=1)

    failure = cache.failure_labels.astype(bool)
    clean = cache.severities == 0
    corrupted = cache.severities > 0

    d1 = np.sum(np.abs(softmax(cache.final_logits) - softmax(cache.probe1_logits)), axis=-1)
    d2 = np.sum(np.abs(softmax(cache.final_logits) - softmax(cache.probe2_logits)), axis=-1)
    raw_confusion = d1 + d2
    z_confusion = (raw_confusion - norm.mean) / (norm.std if norm.std > 0 else 1.0)
    mcp = baselines.mcp_score(cache.final_logits)

    def stats(x: np.ndarray) -> Dict[str, float]:
        if len(x) == 0:
            return {"n": 0}
        return {"n": int(len(x)), "mean": float(np.mean(x)), "std": float(np.std(x)), "median": float(np.median(x))}

    def subset_report(mask: np.ndarray, name: str) -> Dict:
        n = int(mask.sum())
        if n == 0:
            return {"n": 0}
        m_correct = mask & ~failure
        m_wrong = mask & failure

        report = {
            "n": n,
            "accuracy_percent": float(100.0 * (1.0 - np.mean(failure[mask]))),
            "probe1_accuracy_percent": float(100.0 * np.mean(probe1_preds[mask] == cache.labels[mask])),
            "probe2_accuracy_percent": float(100.0 * np.mean(probe2_preds[mask] == cache.labels[mask])),
            "d1_disagreement": {
                "correct": stats(d1[m_correct]),
                "incorrect": stats(d1[m_wrong]),
            },
            "d2_disagreement": {
                "correct": stats(d2[m_correct]),
                "incorrect": stats(d2[m_wrong]),
            },
            "raw_confusion_sum": {
                "correct": stats(raw_confusion[m_correct]),
                "incorrect": stats(raw_confusion[m_wrong]),
            },
            "z_confusion": {
                "correct": stats(z_confusion[m_correct]),
                "incorrect": stats(z_confusion[m_wrong]),
            },
            "probe1_agrees_with_final_rate_percent": {
                "correct": float(100.0 * np.mean(probe1_preds[m_correct] == final_preds[m_correct])) if m_correct.sum() else None,
                "incorrect": float(100.0 * np.mean(probe1_preds[m_wrong] == final_preds[m_wrong])) if m_wrong.sum() else None,
            },
            "probe2_agrees_with_final_rate_percent": {
                "correct": float(100.0 * np.mean(probe2_preds[m_correct] == final_preds[m_correct])) if m_correct.sum() else None,
                "incorrect": float(100.0 * np.mean(probe2_preds[m_wrong] == final_preds[m_wrong])) if m_wrong.sum() else None,
            },
        }

        # Correlation between z_confusion and MCP (final confidence), within this subset.
        if n >= 3 and np.std(z_confusion[mask]) > 0 and np.std(mcp[mask]) > 0:
            r, p = pearsonr(z_confusion[mask], mcp[mask])
            report["pearson_corr_zconfusion_vs_mcp"] = {"r": float(r), "p_value": float(p)}
        else:
            report["pearson_corr_zconfusion_vs_mcp"] = None

        # DIAGNOSTIC ONLY: AUROC if the confusion score's direction were
        # reversed (i.e. treating LOW confusion as the failure signal).
        # This number is NEVER used to change failsense.baselines'
        # canonical orientation or the official results/baselines/*
        # artifacts -- reported here purely to quantify how strongly
        # confusion is anti-correlated with failure in this subset.
        if m_correct.sum() > 0 and m_wrong.sum() > 0:
            original_auroc = metrics.auroc(baselines.to_failure_score("confusion", z_confusion[mask]), failure[mask].astype(int))
            report["confusion_auroc_original_direction__DIAGNOSTIC"] = original_auroc
            report["confusion_auroc_REVERSED_direction__DIAGNOSTIC_ONLY"] = 1.0 - original_auroc
        else:
            report["confusion_auroc_original_direction__DIAGNOSTIC"] = None
            report["confusion_auroc_REVERSED_direction__DIAGNOSTIC_ONLY"] = None

        return report

    return {
        "pool_name": pool_name,
        "num_records": cache.num_records,
        "overall": subset_report(np.ones(len(failure), dtype=bool), "overall"),
        "clean": subset_report(clean, "clean"),
        "corrupted": subset_report(corrupted, "corrupted"),
    }


def main() -> int:
    train_cache = detector_cache.load_detector_cache("detector_train")
    norm = baselines.fit_confusion_normalization(
        train_cache.final_logits, [train_cache.probe1_logits, train_cache.probe2_logits]
    )
    print(f"[analyze_confusion_inversion] confusion-score normalization (fit on detector_train): "
          f"mean={norm.mean:.4f}, std={norm.std:.4f}")

    report = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "purpose": "Diagnostic investigation of the SDN confusion score's AUROC inversion under corruption. "
                   "Uses ONLY the existing detector_train/detector_val caches -- no new extraction, no "
                   "retraining. Does NOT change failsense.baselines' canonical orientation or official results.",
        "confusion_normalization": {"mean": norm.mean, "std": norm.std, "fit_on": "detector_train (80,000 samples)"},
        "pools": {
            "detector_train": analyze_pool("detector_train", norm),
            "detector_val": analyze_pool("detector_val", norm),
        },
    }

    out_path = config.REPORTS_DIR / "confusion_inversion_analysis.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[analyze_confusion_inversion] Wrote {out_path}")

    # ---- Human-readable headline printout ----
    for pool_name in ("detector_train", "detector_val"):
        p = report["pools"][pool_name]
        print(f"\n=== {pool_name} ===")
        for subset in ("clean", "corrupted"):
            s = p[subset]
            if s.get("n", 0) == 0:
                continue
            print(f"  [{subset}] n={s['n']} acc={s['accuracy_percent']:.1f}% "
                  f"probe1_acc={s['probe1_accuracy_percent']:.1f}% probe2_acc={s['probe2_accuracy_percent']:.1f}%")
            print(f"    raw_confusion: correct mean={s['raw_confusion_sum']['correct'].get('mean'):.4f}, "
                  f"incorrect mean={s['raw_confusion_sum']['incorrect'].get('mean'):.4f}")
            print(f"    probe1 agrees-with-final rate: correct={s['probe1_agrees_with_final_rate_percent']['correct']:.1f}%, "
                  f"incorrect={s['probe1_agrees_with_final_rate_percent']['incorrect']:.1f}%")
            print(f"    probe2 agrees-with-final rate: correct={s['probe2_agrees_with_final_rate_percent']['correct']:.1f}%, "
                  f"incorrect={s['probe2_agrees_with_final_rate_percent']['incorrect']:.1f}%")
            print(f"    confusion AUROC: original={s['confusion_auroc_original_direction__DIAGNOSTIC']:.4f}, "
                  f"reversed(diagnostic only)={s['confusion_auroc_REVERSED_direction__DIAGNOSTIC_ONLY']:.4f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
