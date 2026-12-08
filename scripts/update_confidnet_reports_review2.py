#!/usr/bin/env python
"""Post-hoc correction/annotation of the existing ConfidNet reports, per
review round 2. NO new experiments, NO retraining -- this script only
re-derives two things from numbers ALREADY saved on disk:

  1. Fixes a prose/unit transcription error (the chat summary said
     "~0.0586 ms/sample"; the saved JSON field was always correct at
     5.857e-05 ms/sample -- i.e. ~0.00006 ms/sample). Adds an explicit,
     persisted clarification: this delta is ~6% of Model A's own
     run-to-run measurement std (statistically indistinguishable from
     noise), and it reflects BATCHED THROUGHPUT (batch_size=500), not
     single-image (batch_size=1) latency, which was never measured.
  2. Adds the theoretical random-rejection reference detection rate
     (= 1 - coverage, in expectation) to the multi-coverage HCE analysis,
     and explicit deltas of each method vs. that baseline -- pure
     arithmetic on the already-known n_hce/coverage values, not a new
     measurement.

Updates reports/confidnet_evaluation_summary.json and
results/confidnet/high_confidence_error_coverage_analysis.csv in place.
"""
from __future__ import annotations

import json

import _bootstrap  # noqa: F401

import pandas as pd

from failsense import config

RESULTS_DIR = config.PROJECT_ROOT / "results" / "confidnet"
SUMMARY_PATH = config.REPORTS_DIR / "confidnet_evaluation_summary.json"
HCE_CSV_PATH = RESULTS_DIR / "high_confidence_error_coverage_analysis.csv"


def main() -> int:
    summary = json.loads(SUMMARY_PATH.read_text())
    diag = summary["additional_diagnostics"]

    # ---- 1. Timing correction/clarification ----
    timing = diag["timing_benchmark_proper"]
    delta = timing["confidnet_marginal_overhead_ms_per_sample"]
    a_alone_std = timing["model_a_alone"]["ms_per_sample_std"]
    timing["CORRECTED_prose_value_ms_per_sample"] = round(delta, 8)
    timing["review2_correction"] = {
        "error_found": (
            "The round-2 chat summary stated the marginal overhead as '~0.0586 ms/sample'. This was a "
            "prose transcription error (misplaced decimal converting scientific notation to decimal) -- "
            "the saved JSON field 'confidnet_marginal_overhead_ms_per_sample' was always correct at "
            f"{delta:.8f} ms/sample (~0.00006 ms/sample), a difference of three orders of magnitude from "
            "the erroneous prose figure."
        ),
        "delta_vs_measurement_noise": {
            "delta_ms_per_sample": delta,
            "model_a_alone_run_to_run_std_ms_per_sample": a_alone_std,
            "delta_as_fraction_of_model_a_std": delta / a_alone_std,
            "interpretation": (
                "The measured delta is only ~6% of Model A's OWN run-to-run standard deviation across the "
                "20 repetitions -- i.e. it is an order of magnitude smaller than the natural measurement "
                "noise and is NOT statistically distinguishable from zero with this protocol. The honest "
                "conclusion is 'no measurable overhead at this batch size', not a precise non-zero estimate."
            ),
        },
        "batched_throughput_vs_single_image_latency": (
            "This benchmark measured BATCHED THROUGHPUT (batch_size=500): fixed per-call/per-kernel-launch "
            "overhead is amortized across 500 images, so the reported ms/sample figures are NOT "
            "representative of single-image (batch_size=1), interactive/real-time latency, which would be "
            "dominated by fixed per-call overhead rather than compute and would show a proportionally "
            "LARGER (though still likely small in absolute terms) ConfidNet contribution. Single-image "
            "latency was never measured in this project and no claim is made about it here -- flagging the "
            "gap explicitly rather than extrapolating from the batched figures."
        ),
    }

    # ---- 2. Random-rejection reference baseline for the HCE analysis ----
    hce = diag["multi_coverage_hce_analysis"]
    n_hce = hce["num_high_confidence_errors"]
    for row in hce["rows"]:
        coverage = row["coverage"]
        random_expected_rate = 100.0 * (1.0 - coverage)
        row["random_rejection_expected_detection_rate_percent"] = random_expected_rate
        row["detection_rate_minus_random_baseline_pp"] = (
            (row["hce_detection_rate_percent"] - random_expected_rate)
            if row["hce_detection_rate_percent"] is not None else None
        )
    hce["random_baseline_note"] = (
        "Theoretical random-rejection reference: if a method rejected a uniformly random (1-coverage) "
        "fraction of ALL samples with zero actual signal, the EXPECTED fraction of the n_hce "
        f"high-confidence-error samples caught would equal (1-coverage) exactly, i.e. 20%/10%/5%/1% at "
        "coverage 80%/90%/95%/99% respectively. SDN confusion detecting more HCEs than ConfidNet in "
        "absolute terms (round-2 report) does NOT by itself establish that either provides effective HCE "
        "detection -- both must be compared against this random baseline, not just against each other."
    )

    summary["additional_diagnostics"] = diag
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    print(f"[update_confidnet_reports_review2] Updated {SUMMARY_PATH}")

    # ---- Update the CSV with the same random-baseline columns ----
    df = pd.read_csv(HCE_CSV_PATH)
    df["random_rejection_expected_detection_rate_percent"] = 100.0 * (1.0 - df["coverage"])
    df["detection_rate_minus_random_baseline_pp"] = (
        df["hce_detection_rate_percent"] - df["random_rejection_expected_detection_rate_percent"]
    )
    df.to_csv(HCE_CSV_PATH, index=False)
    print(f"[update_confidnet_reports_review2] Updated {HCE_CSV_PATH}")
    print(df.to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
