#!/usr/bin/env python
"""FINAL HELD-OUT TEST EVALUATION. Single, one-shot pass over the reserved
3,000 detector-test image IDs -- the first and only evaluation of these
checkpoints on this data in the entire project. No retraining, no model
selection, no hyperparameter tuning, no checkpoint changes happen here or
as a result of anything this script reports.

Methods (11): MCP, entropy, margin, SDN confusion, ConfidNet (5 baselines);
FailSense V1 (primary proposed model); 3 ablations (repr_only, repr_prob,
prob_disagree); FailSense V2, V3 (complementary unseen-corruption-
generalization investigations).

Subsets (273,000 samples total):
  clean               : 3,000   (detector_test, severity==0)
  seen_corruption     : 45,000  (diagnostic_seen_corruption_test: 3 types x 5 sev x 3,000)
  unseen_corruption   : 225,000 (detector_test, severity>0: 15 types x 5 sev x 3,000)

PRIMARY evaluation (per approved protocol): pooled AURC on seen-corruption.
Macro averages, AUROC, AUPRC, risk-coverage curves and HCE analysis are
complementary evidence, reported for all three subsets.

Requires scripts/build_final_test_unseen_scores_chunked.py (clean +
unseen-corruption, chunked SCORE-ONLY format -- the original
build_final_test_cache.py approach hit a storage-quota wall writing its
~135MB full-feature cache; replaced by 16 small per-chunk files holding
only each method's score + image_id/failure_label/corruption_code/
severity, ~14MB total) and scripts/build_final_test_seen_corruption_cache.py
(seen-corruption, full feature cache -- this one succeeded on the first
attempt and is loaded the original way) to have already been run, and
scripts/verify_bootstrap_preflight.py plus
scripts/verify_chunked_scoring_equivalence.py to have already passed.

Writes:
  results/failsense/final_test/tables/*.csv
  results/failsense/final_test/figures/*.png
  results/failsense/final_test/bootstrap_confidence_intervals.json
  reports/failsense_final_test_evaluation_summary.json
"""
from __future__ import annotations

import datetime
import hashlib
import json
import platform
import time
from pathlib import Path

import _bootstrap  # noqa: F401

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from failsense import config, detector_cache, splits

import _final_test_common as ftc

RESULTS_DIR = config.PROJECT_ROOT / "results" / "failsense" / "final_test"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

CHECKPOINT_FILES = (
    "probe_layer1_best.pt", "probe_layer2_best.pt", "confidnet_best.pt",
    "failsense_v1_best.pt", "failsense_v2_best.pt", "failsense_v3_best.pt",
    "failsense_ablation_repr_only_best.pt", "failsense_ablation_repr_prob_best.pt",
    "failsense_ablation_prob_disagree_best.pt",
)
B_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 42


def checkpoint_hashes() -> dict:
    ckpt_dir = config.RUNTIME_DIR / "checkpoints"
    return {f: hashlib.sha256((ckpt_dir / f).read_bytes()).hexdigest() for f in CHECKPOINT_FILES}


def verify_checkpoints_unchanged() -> dict:
    before = json.loads((config.REPORTS_DIR / "checkpoint_hashes_before_final_test.json").read_text())
    before = before["checkpoint_sha256_before_final_test"]
    now = checkpoint_hashes()
    mismatches = {f: {"before": before[f], "now": now[f]} for f in CHECKPOINT_FILES if before[f] != now[f]}
    return {"checked_files": list(CHECKPOINT_FILES), "mismatches": mismatches, "all_unchanged": len(mismatches) == 0}


def model_a_canonical_test_set_accuracy_documentation() -> dict:
    """Accurate record of the ONE prior occasion Model A's own (generic,
    non-failure-detection) accuracy was measured on the full canonical
    10,000-image CIFAR-10 test set -- BEFORE the detector train/val/test
    split existed, and under a normalization std that was itself later
    superseded. Verified directly from SLURM logs and config.py's own
    documented history, not from memory:
      - scripts/sanity_check.py --with-test-eval, jobs 1389596 (19:28:30
        UTC) and 1389651, both 2026-12-07 -- measured 92.11% top-1 vs. the
        92.60% the pinned upstream repo reports (0.49pp gap, within the
        1.0pp tolerance) -- under the PRE-correction std assumption
        (0.2471, 0.2435, 0.2616), per config.py's own "PREVIOUS ASSUMPTION
        (superseded)" comment, which explicitly attributes that 92.11%
        figure to the old std.
      - config.py was committed (89cf184, 2026-12-08 00:00:40) already
        containing the VERIFIED std (0.2023, 0.1994, 0.2010), sourced from
        the upstream training log -- every cache/model in this project
        uses ONLY this verified std.
      - detector_split_ids.json (the train/val/test partition) was created
        at 2026-12-08 00:02:22, i.e. AFTER that config.py commit.
      - Job 1389744 (19:55:59, 2026-12-07) explicitly SKIPPED the test-set
        eval ("Experimental splits are not yet established; the test set
        is intentionally left untouched by this run.") -- this is the run
        reflected in the current reports/model_a_summary.json
        (preprocessing_verification: null).
    Conclusion: the full-canonical-test-set accuracy check that exists
    (92.11%) was a Model A PREPROCESSING sanity check -- confirming Model
    A's own generic classification accuracy / the normalization constants
    -- not any failure-detection metric, decision, or model-selection
    step; it predates both the verified std and the existence of the
    reserved detector-test IDs, so it is not a violation of this project's
    "never touch the reserved 3,000" rule. It also means Model A's
    accuracy under the CURRENT, verified preprocessing pipeline has never
    itself been separately re-measured on the full canonical test set in
    this project (nor should it be now, under the current no-further-
    computation scope of this final evaluation).
    """
    return {
        "measurement": {
            "num_test_images": 10000, "measured_top1_accuracy_percent": 92.11,
            "reported_top1_accuracy_percent": 92.60, "abs_difference_pp": 0.49, "tolerance_pp": 1.0, "passed": True,
        },
        "normalization_used_for_this_measurement": {
            "std": [0.2471, 0.2435, 0.2616],
            "status": "superseded -- this is NOT the std used anywhere else in this project",
        },
        "normalization_currently_used_throughout_project": {
            "mean": list(config.CIFAR10_MEAN), "std": list(config.CIFAR10_STD),
            "source": "chenyaofo/pytorch-cifar-models' own published training log for this checkpoint",
        },
        "chronology": [
            "2026-12-07 19:28:30 UTC -- SLURM job 1389596: sanity_check.py --with-test-eval, measured 92.11% "
            "(under the since-superseded std). Split did not yet exist.",
            "2026-12-07 19:55:59 UTC -- SLURM job 1389651: repeat, same 92.11% (determinism check).",
            "2026-12-07 ~19:56 - 2026-12-08 00:00 UTC -- normalization std corrected to the verified values; "
            "every detector cache/model built from this point on uses only the verified std.",
            "2026-12-07 19:55:59 UTC -- SLURM job 1389744: sanity_check.py (no --with-test-eval) -- test-set "
            "eval explicitly skipped, this is the run reflected in the current model_a_summary.json.",
            "2026-12-08 00:00:40 UTC -- config.py committed with the verified std.",
            "2026-12-08 00:02:22 UTC -- detector_split_ids.json created (train/val/test partition). From this "
            "point on, the reserved 3,000 detector-test IDs were never accessed again until this final "
            "evaluation.",
        ],
        "conclusion": (
            "The only full-canonical-test-set Model A accuracy check in this project (92.11%) is a "
            "preprocessing/normalization sanity check under a since-superseded std, performed BEFORE the "
            "detector train/val/test split existed. It never touched any failure-detection decision, and it "
            "predates the reserved test IDs' existence as a concept, so it is not a breach of this project's "
            "test-isolation rule. Model A's accuracy under the CURRENTLY-used, verified preprocessing has not "
            "been separately re-measured on the full canonical test set in this project."
        ),
    }


def corruption_mask_by_names(cache, names) -> dict:
    return {name: ftc.corruption_mask(cache, name) for name in names}


def macro_average_from_rows(rows: list, type_names, subset_label: str) -> list:
    relevant = [r for r in rows if r["subset"] in {f"{subset_label}_{n}" for n in type_names}]
    return ftc.macro_average_rows(relevant, f"{subset_label}_macro_average")


def plot_risk_coverage(raw_scores: dict, failure_labels: np.ndarray, title: str, out_path: Path, methods) -> None:
    from failsense import metrics as metrics_mod
    fig, ax = plt.subplots(figsize=(7, 6))
    for name in methods:
        conf = ftc.to_confidence(name, raw_scores[name])
        coverage, risk = metrics_mod.risk_coverage_curve(conf, failure_labels)
        area = metrics_mod.aurc(conf, failure_labels)
        ax.plot(coverage, risk, label=f"{ftc.METHOD_LABELS[name]} (AURC={area:.4f})",
                 color=ftc.METHOD_COLORS.get(name, "#333333"), linewidth=1.3)
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Risk (selective error rate)")
    ax.set_title(f"Risk-Coverage -- {title}")
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> int:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[run_final_test_evaluation] device = {device}")
    t_start = time.time()

    hashes_before_check = verify_checkpoints_unchanged()
    print(f"[run_final_test_evaluation] Checkpoint-hash check (vs. pre-final-test snapshot): "
          f"all_unchanged={hashes_before_check['all_unchanged']}")
    assert hashes_before_check["all_unchanged"], f"Checkpoint mutated! {hashes_before_check['mismatches']}"

    split = splits.load_split()
    test_id_set = set(split.test_ids.tolist())
    train_id_set = set(split.train_ids.tolist())
    val_id_set = set(split.val_ids.tolist())

    # --- clean + unseen-corruption: chunked, score-only format (16 small files) ---
    chunks_dir = config.RUNTIME_DIR / "detector_cache" / "final_test_unseen_chunks"
    chunk_names = ["clean"] + list(ftc.STANDARD_CORRUPTIONS)
    expected_chunk_counts = {"clean": 3_000, **{n: 15_000 for n in ftc.STANDARD_CORRUPTIONS}}
    loaded_chunks = []
    for name in chunk_names:
        path = chunks_dir / f"{name}.npz"
        check = ftc.verify_scores_only_chunk_integrity(path, expected_chunk_counts[name])
        assert check["passed"], f"Chunk '{name}' failed integrity check: {check}"
        loaded_chunks.append(ftc.load_scores_only_chunk(path))
    test_data = ftc.concatenate_scores_only(loaded_chunks)
    test_scores = test_data.scores

    # --- seen-corruption: PRESERVED, already-valid full-feature cache (unchanged path) ---
    diag_test_cache = detector_cache.load_detector_cache("diagnostic_seen_corruption_test")

    assert set(test_data.image_ids.tolist()) == test_id_set
    assert set(diag_test_cache.image_ids.tolist()) == test_id_set
    assert len(test_data.image_ids) == 228_000, len(test_data.image_ids)
    assert len(diag_test_cache.image_ids) == 45_000, len(diag_test_cache.image_ids)
    assert int((test_data.severities == 0).sum()) == 3_000
    assert int((test_data.severities > 0).sum()) == 225_000
    print("[run_final_test_evaluation] Test data loaded and re-verified: 228,000 (chunked, score-only) + "
          "45,000 (diagnostic_seen_corruption_test, full feature cache) = 273,000 total samples, "
          "all from the reserved test IDs only.")

    artifacts = ftc.FrozenArtifacts(device)
    print(f"[run_final_test_evaluation] Frozen artifacts loaded: FailSense V1 "
          f"({artifacts.fs1_model.num_parameters()} params), V2 ({artifacts.fs2_model.num_parameters()}), "
          f"V3 ({artifacts.fs3_model.num_parameters()}), ConfidNet, 3 ablations, both probes. "
          f"(Confusion normalization still fit on detector_train only, as always.)")

    # test_scores already computed (during the chunked build, using this exact same
    # compute_all_method_scores code -- verified equivalent on val/train data by
    # scripts/verify_chunked_scoring_equivalence.py). Only the seen-corruption cache
    # still needs scoring here, since it kept its full raw-feature cache.
    diag_scores = ftc.compute_all_method_scores(diag_test_cache, artifacts)
    print("[run_final_test_evaluation] Scored all 11 methods on the seen-corruption cache "
          "(clean+unseen scores were already computed during the chunked build).")

    # =========================================================================
    # 1) CLEAN
    # =========================================================================
    clean_mask = test_data.severities == 0
    clean_rows = ftc.evaluate_mask(test_scores, test_data.failure_labels, clean_mask, "clean")
    clean_df = pd.DataFrame(clean_rows)
    clean_csv = TABLES_DIR / "clean_results.csv"
    clean_df.to_csv(clean_csv, index=False)
    print(f"[run_final_test_evaluation] Wrote {clean_csv} ({len(clean_df)} rows)")

    # =========================================================================
    # 2) SEEN-CORRUPTION (PRIMARY evaluation lives here): pooled, per-type, per-severity, macro-avg
    # =========================================================================
    seen_rows = []
    seen_rows.extend(ftc.evaluate_mask(
        diag_scores, diag_test_cache.failure_labels,
        np.ones(len(diag_test_cache.failure_labels), dtype=bool), "seen_corruption_all",
    ))
    for name in ftc.SEEN_CORRUPTIONS:
        mask = ftc.corruption_mask(diag_test_cache, name)
        seen_rows.extend(ftc.evaluate_mask(diag_scores, diag_test_cache.failure_labels, mask, f"seen_corruption_{name}"))
    for sev in range(1, 6):
        mask = diag_test_cache.severities == sev
        seen_rows.extend(ftc.evaluate_mask(diag_scores, diag_test_cache.failure_labels, mask, f"seen_corruption_severity_{sev}"))
    seen_macro = macro_average_from_rows(seen_rows, ftc.SEEN_CORRUPTIONS, "seen_corruption")
    seen_df = pd.DataFrame(seen_rows)
    seen_macro_df = pd.DataFrame(seen_macro)
    seen_csv = TABLES_DIR / "seen_corruption_results.csv"
    seen_macro_csv = TABLES_DIR / "seen_corruption_macro_average.csv"
    seen_df.to_csv(seen_csv, index=False)
    seen_macro_df.to_csv(seen_macro_csv, index=False)
    print(f"[run_final_test_evaluation] Wrote {seen_csv} ({len(seen_df)} rows) and {seen_macro_csv}")

    primary_row = seen_df[(seen_df.subset == "seen_corruption_all") & (seen_df.method == ftc.PRIMARY_METHOD)].iloc[0]
    print(f"[run_final_test_evaluation] *** PRIMARY RESULT: pooled AURC on seen-corruption, FailSense V1 = "
          f"{primary_row['aurc']:.6f} (AUROC={primary_row['auroc']:.6f}, AUPRC={primary_row['auprc']:.6f}, "
          f"n={int(primary_row['num_samples'])}) ***")

    # =========================================================================
    # 3) UNSEEN-CORRUPTION: pooled, per-type (15), per-severity (5), macro-avg
    # =========================================================================
    unseen_rows = []
    unseen_mask_all = test_data.severities > 0
    unseen_rows.extend(ftc.evaluate_mask(test_scores, test_data.failure_labels, unseen_mask_all, "unseen_corruption_all"))
    for name in ftc.STANDARD_CORRUPTIONS:
        mask = ftc.corruption_mask(test_data, name)
        unseen_rows.extend(ftc.evaluate_mask(test_scores, test_data.failure_labels, mask, f"unseen_corruption_{name}"))
    for sev in range(1, 6):
        mask = test_data.severities == sev
        unseen_rows.extend(ftc.evaluate_mask(test_scores, test_data.failure_labels, mask, f"unseen_corruption_severity_{sev}"))
    unseen_macro = macro_average_from_rows(unseen_rows, ftc.STANDARD_CORRUPTIONS, "unseen_corruption")
    unseen_df = pd.DataFrame(unseen_rows)
    unseen_macro_df = pd.DataFrame(unseen_macro)
    unseen_csv = TABLES_DIR / "unseen_corruption_results.csv"
    unseen_macro_csv = TABLES_DIR / "unseen_corruption_macro_average.csv"
    unseen_df.to_csv(unseen_csv, index=False)
    unseen_macro_df.to_csv(unseen_macro_csv, index=False)
    print(f"[run_final_test_evaluation] Wrote {unseen_csv} ({len(unseen_df)} rows) and {unseen_macro_csv}")

    # =========================================================================
    # 4) HCE analysis: clean, seen_corruption_all (pooled), unseen_corruption_all (pooled)
    # =========================================================================
    hce_clean = ftc.multi_coverage_hce_analysis(
        test_data.failure_labels[clean_mask], test_data.severities[clean_mask],
        {k: v[clean_mask] for k, v in test_scores.items()}, "clean",
    )
    hce_seen = ftc.multi_coverage_hce_analysis(
        diag_test_cache.failure_labels, diag_test_cache.severities, diag_scores, "seen_corruption_all",
    )
    hce_unseen = ftc.multi_coverage_hce_analysis(
        test_data.failure_labels[unseen_mask_all], test_data.severities[unseen_mask_all],
        {k: v[unseen_mask_all] for k, v in test_scores.items()}, "unseen_corruption_all",
    )
    for label, hce in (("clean", hce_clean), ("seen_corruption", hce_seen), ("unseen_corruption", hce_unseen)):
        df = pd.DataFrame(hce["rows"])
        path = TABLES_DIR / f"hce_analysis_{label}.csv"
        df.to_csv(path, index=False)
        print(f"[run_final_test_evaluation] Wrote {path} ({len(df)} rows)")

    # =========================================================================
    # 5) Risk-coverage figures
    # =========================================================================
    plot_risk_coverage({k: v[clean_mask] for k, v in test_scores.items()}, test_data.failure_labels[clean_mask],
                        "Clean (final test)", FIGURES_DIR / "risk_coverage_clean.png", ftc.ALL_METHODS)
    plot_risk_coverage(diag_scores, diag_test_cache.failure_labels,
                        "Seen corruption (final test, pooled)", FIGURES_DIR / "risk_coverage_seen_corruption.png",
                        ftc.ALL_METHODS)
    plot_risk_coverage({k: v[unseen_mask_all] for k, v in test_scores.items()}, test_data.failure_labels[unseen_mask_all],
                        "Unseen corruption (final test, pooled)", FIGURES_DIR / "risk_coverage_unseen_corruption.png",
                        ftc.ALL_METHODS)
    print(f"[run_final_test_evaluation] Wrote risk-coverage figures to {FIGURES_DIR}")

    # =========================================================================
    # 6) AUROC summary bar figure across the 3 top-level subsets
    # =========================================================================
    fig, ax = plt.subplots(figsize=(11, 6))
    top_level = [("clean", clean_rows), ("seen_corruption_all", seen_rows), ("unseen_corruption_all", unseen_rows)]
    x = np.arange(3)
    width = 0.8 / len(ftc.ALL_METHODS)
    for i, name in enumerate(ftc.ALL_METHODS):
        values = []
        for subset_key, rows in top_level:
            row = next(r for r in rows if r["subset"] == subset_key and r["method"] == name)
            values.append(row["auroc"])
        ax.bar(x + i * width, values, width=width, label=ftc.METHOD_LABELS[name], color=ftc.METHOD_COLORS[name])
    ax.set_xticks(x + width * (len(ftc.ALL_METHODS) - 1) / 2)
    ax.set_xticklabels(["Clean", "Seen corruption\n(pooled)", "Unseen corruption\n(pooled)"])
    ax.set_ylabel("AUROC")
    ax.set_title("Final test evaluation -- AUROC by subset, all 11 methods")
    ax.legend(fontsize=7, ncol=2, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "auroc_summary_all_methods.png", dpi=150)
    plt.close(fig)

    # =========================================================================
    # 7) Paired, image-ID-clustered bootstrap CIs (B=2000, seed=42)
    # =========================================================================
    print(f"[run_final_test_evaluation] Running paired bootstrap (B={B_BOOTSTRAP}) -- this is the slowest step ...")
    t_boot = time.time()

    def by_method(raw_scores, mask=None):
        sliced = raw_scores if mask is None else {k: v[mask] for k, v in raw_scores.items()}
        fscore = {m: ftc.to_failure_score(m, v) for m, v in sliced.items()}
        conf = {m: ftc.to_confidence(m, v) for m, v in sliced.items()}
        return fscore, conf

    clean_fscore, clean_conf = by_method(test_scores, clean_mask)
    seen_fscore, seen_conf = by_method(diag_scores)
    unseen_fscore, unseen_conf = by_method(test_scores, unseen_mask_all)

    bootstrap_report = {
        "clean": ftc.bootstrap_subset_report(
            image_ids=test_data.image_ids[clean_mask], fscore_by_method=clean_fscore, conf_by_method=clean_conf,
            failure_labels=test_data.failure_labels[clean_mask], corruption_codes=test_data.corruption_codes[clean_mask],
            corruption_type_names=[], subset_label="clean", B=B_BOOTSTRAP, seed=BOOTSTRAP_SEED,
            methods=list(ftc.ALL_METHODS), include_macro_average=False,
        ),
        "seen_corruption_all": ftc.bootstrap_subset_report(
            image_ids=diag_test_cache.image_ids, fscore_by_method=seen_fscore, conf_by_method=seen_conf,
            failure_labels=diag_test_cache.failure_labels, corruption_codes=diag_test_cache.corruption_codes,
            corruption_type_names=list(ftc.SEEN_CORRUPTIONS), subset_label="seen_corruption_all",
            B=B_BOOTSTRAP, seed=BOOTSTRAP_SEED, methods=list(ftc.ALL_METHODS), include_macro_average=True,
        ),
        "unseen_corruption_all": ftc.bootstrap_subset_report(
            image_ids=test_data.image_ids[unseen_mask_all], fscore_by_method=unseen_fscore, conf_by_method=unseen_conf,
            failure_labels=test_data.failure_labels[unseen_mask_all], corruption_codes=test_data.corruption_codes[unseen_mask_all],
            corruption_type_names=list(ftc.STANDARD_CORRUPTIONS), subset_label="unseen_corruption_all",
            B=B_BOOTSTRAP, seed=BOOTSTRAP_SEED, methods=list(ftc.ALL_METHODS), include_macro_average=True,
        ),
    }
    bootstrap_elapsed = time.time() - t_boot
    bootstrap_path = RESULTS_DIR / "bootstrap_confidence_intervals.json"
    bootstrap_path.write_text(json.dumps(bootstrap_report, indent=2))
    print(f"[run_final_test_evaluation] Bootstrap finished in {bootstrap_elapsed:.1f}s. Wrote {bootstrap_path}")

    primary_ci = bootstrap_report["seen_corruption_all"]["methods"][ftc.PRIMARY_METHOD]["pooled"]["aurc"]
    print(f"[run_final_test_evaluation] *** PRIMARY RESULT WITH 95% CI: pooled AURC on seen-corruption, "
          f"FailSense V1 = {primary_ci['point_estimate']:.6f} [{primary_ci['ci_lower']:.6f}, {primary_ci['ci_upper']:.6f}] ***")

    # =========================================================================
    # 8) Checkpoint-hash re-verification (after) + Model A documentation + consolidated summary
    # =========================================================================
    hashes_after_check = verify_checkpoints_unchanged()
    assert hashes_after_check["all_unchanged"], f"Checkpoint mutated during evaluation! {hashes_after_check['mismatches']}"

    key_comparison_seen_aurc = {
        name: float(seen_df[(seen_df.subset == "seen_corruption_all") & (seen_df.method == name)]["aurc"].iloc[0])
        for name in ftc.ALL_METHODS
    }
    key_comparison_clean_auroc = {
        name: float(clean_df[(clean_df.subset == "clean") & (clean_df.method == name)]["auroc"].iloc[0])
        for name in ftc.ALL_METHODS
    }
    key_comparison_unseen_auroc = {
        name: float(unseen_df[(unseen_df.subset == "unseen_corruption_all") & (unseen_df.method == name)]["auroc"].iloc[0])
        for name in ftc.ALL_METHODS
    }

    total_elapsed = time.time() - t_start
    summary = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hardware": {"python_version": platform.python_version(), "torch_version": torch.__version__,
                     "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        "scope": {
            "no_retraining": True, "no_model_selection": True, "no_hyperparameter_tuning": True,
            "no_checkpoint_changes": True, "single_one_shot_pass": True,
        },
        "data_isolation": {
            "test_ids_count": len(test_id_set),
            "train_val_test_disjoint": bool(test_id_set.isdisjoint(train_id_set) and test_id_set.isdisjoint(val_id_set)),
            "total_samples": int(len(test_data.image_ids) + len(diag_test_cache.image_ids)),
            "clean_samples": 3000, "seen_corruption_samples": 45000, "unseen_corruption_samples": 225000,
            "speckle_noise_excluded_from_unseen": True,
            "speckle_noise_exclusion_reason": "Influenced V2/V3 checkpoint selection during validation; not a "
                                               "clean, never-touched unseen-corruption type for the final test.",
        },
        "storage_format": {
            "clean_and_unseen_corruption": "chunked, score-only (16 files, ~14MB total) -- replaces the original "
                                            "full-feature-cache approach, which hit a storage-quota wall writing "
                                            "its ~135MB file. Verified equivalent to the full-feature pipeline on "
                                            "detector_val/detector_train by "
                                            "scripts/verify_chunked_scoring_equivalence.py "
                                            "(reports/failsense_chunked_scoring_equivalence_summary.json).",
            "seen_corruption": "full feature cache, unchanged (diagnostic_seen_corruption_test_cache.npz, "
                                "succeeded on its first build attempt, preserved as-is).",
        },
        "checkpoint_integrity": {"before": hashes_before_check, "after": hashes_after_check},
        "model_a_canonical_test_set_accuracy_documentation": model_a_canonical_test_set_accuracy_documentation(),
        "primary_result": {
            "metric": "pooled AURC, seen-corruption subset (45,000 samples)", "method": ftc.PRIMARY_METHOD,
            "point_estimate": float(primary_row["aurc"]),
            "ci_95_lower": primary_ci["ci_lower"], "ci_95_upper": primary_ci["ci_upper"],
            "auroc_complementary": float(primary_row["auroc"]), "auprc_complementary": float(primary_row["auprc"]),
        },
        "key_aurc_comparison_seen_corruption_pooled": key_comparison_seen_aurc,
        "key_auroc_comparison_clean": key_comparison_clean_auroc,
        "key_auroc_comparison_unseen_corruption_pooled": key_comparison_unseen_auroc,
        "bootstrap_protocol": {
            "method": "paired, image-ID-clustered percentile bootstrap", "B": B_BOOTSTRAP, "seed": BOOTSTRAP_SEED,
            "ci_type": "95% percentile (2.5/97.5)", "elapsed_seconds": bootstrap_elapsed,
            "preflight_verification": "reports/failsense_final_test_preflight_summary.json (passed before any test data was touched)",
        },
        "runtime_seconds_total": total_elapsed,
        "results_files": {
            "clean_csv": str(clean_csv), "seen_corruption_csv": str(seen_csv), "seen_corruption_macro_csv": str(seen_macro_csv),
            "unseen_corruption_csv": str(unseen_csv), "unseen_corruption_macro_csv": str(unseen_macro_csv),
            "hce_csvs": [str(TABLES_DIR / f"hce_analysis_{n}.csv") for n in ("clean", "seen_corruption", "unseen_corruption")],
            "bootstrap_json": str(bootstrap_path), "figures_dir": str(FIGURES_DIR),
        },
    }
    out_path = config.REPORTS_DIR / "failsense_final_test_evaluation_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"[run_final_test_evaluation] Wrote {out_path}")
    print(f"[run_final_test_evaluation] Total runtime: {total_elapsed/60:.1f} minutes.")
    print("\n[run_final_test_evaluation] Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
