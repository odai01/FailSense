#!/usr/bin/env python
"""Unified computational efficiency benchmark: Model A alone, the 4
training-free baselines (MCP, entropy, margin, SDN confusion), ConfidNet,
and FailSense V1/V2/V3 -- parameter counts, additional-parameter
overhead, detector-only cost, and end-to-end cost (single-image latency +
batch-500 throughput), under one shared, controlled protocol.

Key methodology points (per the approved proposal and two rounds of review):
  - Reproducibly-RANDOMIZED, INTERLEAVED repetition order across methods
    within each timing block (never method-by-method), to avoid
    confounding GPU thermal/clock drift with method identity. The exact
    per-round permutation sequence (seed=42) is logged for transparency.
  - FOUR separate, minimal-hook ModelA instances (layer_names=(),
    ("layer3",), ("layer1","layer2"), ("layer1","layer2","layer3")) so
    every method incurs ONLY the hook/pooling overhead it actually needs:
    MCP/entropy/margin get zero hooks; ConfidNet gets only its layer3
    hook (no layer1/layer2); SDN confusion gets its OWN dedicated
    layer1+layer2-only path (no layer3 hook, no layer3 pooling -- an
    earlier version of this script reused the 3-hook, full-pooling path
    for confusion too, inflating its measured cost); V1/V2/V3 use the
    3-hook path since they genuinely need all three layers. model.py
    itself is NOT modified -- this reuses its existing `layer_names`
    parameter, unchanged.
  - Each FailSense variant's standardization mean/std is loaded onto the
    GPU ONCE, before any timed region (fs{1,2,3}_mean_t/std_t) -- an
    earlier version of fs_features()/fs_e2e() re-did this CPU->GPU
    transfer on every single timed call, which both wasted time and (more
    importantly) measured something no real deployment would do.
  - GPU-resident feature construction via failsense.gpu_inference,
    whose equivalence to the existing numpy pipeline (incl. V2's exact
    anchor formula) is VERIFIED FIRST, before any timing number is
    trusted -- both at the feature level and at the FINAL SCORE level
    (every method, including a from-raw-pixels fresh-image path).
  - FP32 throughout, with ONE documented exception: V2's anchor clamp/log
    sub-step is computed in float64 (see gpu_inference.gpu_mcp_anchor_logit),
    mirroring the numpy original's own deliberate precision choice -- the
    benchmark's `protocol.precision` field states this explicitly rather
    than describing the whole benchmark as FP32.
  - Warm-up discarded per method, torch.cuda.synchronize() around every
    single timed repetition, mean/std/median/min reported (not just
    mean).
  - V1 vs. V3 compared via an actual two-sample statistical test
    (Welch's t-test + Mann-Whitney U) on the raw per-repeat samples, not
    an eyeballed "looks similar" claim.

Does NOT modify any existing checkpoint, result, or model.py. Does NOT
access the final test set (uses only the existing detector_val image IDs,
same as every prior end-to-end timing section in this project). No
training.

Writes to results/failsense/efficiency/ and reports/failsense_efficiency_benchmark_summary.json.
"""
from __future__ import annotations

import datetime
import json
import platform
import time
from pathlib import Path
from typing import Callable, Dict, List

import _bootstrap  # noqa: F401

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats as scipy_stats

from failsense import baselines, config, confidnet, detector_cache, failsense_v1, failsense_v2, failsense_v3, gpu_inference, splits
from failsense.data import get_cifar10_test_subset_loader
from failsense.features import global_average_pool
from failsense.model import load_model_a
from failsense.probes import load_checkpoint as load_probe_checkpoint

RESULTS_DIR = config.PROJECT_ROOT / "results" / "failsense" / "efficiency"
SEED = 42
WARMUP = 10
REPEATS_B1 = 50
REPEATS_B500 = 30
BATCH_SIZE = 500
EQUIVALENCE_CHECK_N = 2000  # samples from detector_val used for the GPU-vs-numpy equivalence check


# --------------------------------------------------------------------------
# Interleaved, reproducibly-randomized timing harness
# --------------------------------------------------------------------------
def time_interleaved(methods: Dict[str, Callable[[], None]], repeats: int, warmup: int, seed: int, device: torch.device) -> dict:
    names = list(methods.keys())

    # Warm up each method separately first (cuDNN autotune, lazy CUDA init,
    # GPU clock ramp-up) -- NOT part of the interleaved, measured rounds.
    for name in names:
        for _ in range(warmup):
            with torch.no_grad():
                methods[name]()
        if device.type == "cuda":
            torch.cuda.synchronize()

    rng = np.random.default_rng(seed)
    samples: Dict[str, List[float]] = {name: [] for name in names}
    order_log: List[List[str]] = []
    for _ in range(repeats):
        perm = rng.permutation(names).tolist()
        order_log.append(perm)
        for name in perm:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                methods[name]()
            if device.type == "cuda":
                torch.cuda.synchronize()
            samples[name].append(time.perf_counter() - t0)
    return {"samples": samples, "interleaving_order": order_log, "seed": seed, "repeats": repeats, "warmup": warmup}


def summarize_samples(samples: List[float], batch_size: int) -> dict:
    """NOTE on units (an earlier written summary of this project's results
    mis-stated this and is corrected here): `mean_seconds` is the time for
    the WHOLE batch (batch_size images); `ms_per_batch_mean` is just that
    in milliseconds; `ms_per_sample_mean` divides by batch_size to get a
    PER-IMAGE figure. These are NOT interchangeable -- ms_per_batch_mean /
    batch_size == ms_per_sample_mean, and throughput == batch_size /
    mean_seconds, by construction.
    """
    arr = np.array(samples)
    return {
        "n": len(arr),
        "mean_seconds": float(arr.mean()), "std_seconds": float(arr.std()),
        "median_seconds": float(np.median(arr)), "min_seconds": float(arr.min()), "max_seconds": float(arr.max()),
        "ms_per_batch_mean": float(1000 * arr.mean()),
        "ms_per_sample_mean": float(1000 * arr.mean() / batch_size),
        "ms_per_sample_std": float(1000 * arr.std() / batch_size),
        "throughput_samples_per_sec_mean": float(batch_size / arr.mean()),
    }


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[run_efficiency_benchmark] device = {device}")
    if device.type == "cuda":
        print(f"[run_efficiency_benchmark] GPU: {torch.cuda.get_device_name(device)}")

    # ---- Load FOUR separate, minimal-hook ModelA instances (model.py UNCHANGED) ----
    model_a_logits_only = load_model_a(device, layer_names=())                         # zero hooks
    model_a_layer3_only = load_model_a(device, layer_names=("layer3",))                # 1 hook (ConfidNet)
    model_a_layer12_only = load_model_a(device, layer_names=("layer1", "layer2"))      # 2 hooks (SDN confusion ONLY -- no layer3 pooling)
    model_a_full = load_model_a(device, layer_names=("layer1", "layer2", "layer3"))    # 3 hooks (V1/V2/V3, which genuinely need all three)
    probe1 = load_probe_checkpoint("layer1", device=device)
    probe2 = load_probe_checkpoint("layer2", device=device)
    cn_model = confidnet.load_checkpoint(device)
    fs1_model, fs1_stats = failsense_v1.load_checkpoint(device)
    fs2_model, fs2_stats = failsense_v2.load_checkpoint(device)
    fs3_model, fs3_stats, _fs3_mean_fill = failsense_v3.load_checkpoint(device)
    print("[run_efficiency_benchmark] All frozen artifacts loaded.")

    # ---- Preload each FailSense variant's standardization mean/std onto the  ----
    # ---- GPU ONCE here, outside every timed region. fs_features()/fs_e2e()  ----
    # ---- below take these tensors directly -- no per-call CPU->GPU transfer. ----
    fs1_mean_t = torch.from_numpy(fs1_stats.mean).float().to(device)
    fs1_std_t = torch.from_numpy(fs1_stats.std).float().to(device)
    fs2_mean_t = torch.from_numpy(fs2_stats.mean).float().to(device)
    fs2_std_t = torch.from_numpy(fs2_stats.std).float().to(device)
    fs3_mean_t = torch.from_numpy(fs3_stats.mean).float().to(device)
    fs3_std_t = torch.from_numpy(fs3_stats.std).float().to(device)

    train_cache = detector_cache.load_detector_cache("detector_train")
    val_cache = detector_cache.load_detector_cache("detector_val")
    split = splits.load_split()
    test_id_set = set(split.test_ids.tolist())
    assert test_id_set.isdisjoint(set(val_cache.image_ids.tolist()))
    assert test_id_set.isdisjoint(set(train_cache.image_ids.tolist()))
    print("[run_efficiency_benchmark] Split isolation verified -- final-test IDs untouched.")

    confusion_norm = baselines.fit_confusion_normalization(
        train_cache.final_logits, [train_cache.probe1_logits, train_cache.probe2_logits]
    )

    # =========================================================================
    # STEP 1 (REQUIRED BEFORE ANY TIMING): GPU-vs-numpy feature equivalence
    # =========================================================================
    class _SlicedCache:
        """Minimal stand-in exposing just the fields gpu_inference.verify_gpu_feature_equivalence
        and the numpy pipeline functions it calls actually read, sliced to the
        first `n` samples of the existing detector_val cache."""

        def __init__(self, cache, n: int):
            self.final_logits = cache.final_logits[:n]
            self.probe1_logits = cache.probe1_logits[:n]
            self.probe2_logits = cache.probe2_logits[:n]
            self.pooled_layer1 = cache.pooled_layer1[:n]
            self.pooled_layer2 = cache.pooled_layer2[:n]
            self.pooled_layer3 = cache.pooled_layer3[:n]

    n = EQUIVALENCE_CHECK_N
    eq_input = _SlicedCache(val_cache, n)
    equivalence = gpu_inference.verify_gpu_feature_equivalence(eq_input, confusion_norm, fs1_stats, fs2_stats, fs3_stats, device)
    print(f"[run_efficiency_benchmark] GPU-vs-numpy FEATURE equivalence check (n={n}):")
    print(json.dumps(equivalence, indent=2))
    (RESULTS_DIR / "gpu_feature_construction_equivalence_check.json").write_text(json.dumps(equivalence, indent=2))
    assert equivalence["all_passed"], "GPU feature construction does NOT match the existing numpy pipeline -- aborting before any timing."
    print("[run_efficiency_benchmark] Feature equivalence check PASSED.")

    # =========================================================================
    # STEP 1B (REQUIRED BEFORE ANY TIMING): FINAL-SCORE equivalence, every
    # method, including a completely FRESH end-to-end forward pass on raw
    # images (not reusing any cached value) -- stronger than the feature-
    # level check above, which only verified intermediate quantities.
    # =========================================================================
    clean_mask_eq = val_cache.severities == 0
    clean_image_ids = val_cache.image_ids[clean_mask_eq].tolist()
    clean_loader = get_cifar10_test_subset_loader(clean_image_ids, batch_size=len(clean_image_ids), download=False)
    images_clean, _clean_labels = next(iter(clean_loader))
    images_clean = images_clean.to(device=device, dtype=torch.float32)
    print(f"[run_efficiency_benchmark] Loaded {images_clean.shape[0]} fresh clean images (detector_val severity==0, "
          f"same image IDs and row order as the cache) for the final-score end-to-end check.")

    final_score_check = gpu_inference.verify_final_score_equivalence(
        val_cache, confusion_norm, cn_model, fs1_model, fs1_stats, fs2_model, fs2_stats, fs3_model, fs3_stats,
        model_a_full, probe1, probe2, images_clean, device,
    )
    print(f"[run_efficiency_benchmark] FINAL-SCORE equivalence check (clean subset, n={final_score_check['n_clean_samples']}):")
    print(json.dumps(final_score_check, indent=2))
    (RESULTS_DIR / "final_score_equivalence_check.json").write_text(json.dumps(final_score_check, indent=2))
    if not final_score_check["all_passed"]:
        print("[run_efficiency_benchmark] *** WARNING: at least one method's FINAL SCORE equivalence check did "
              "NOT pass the blanket tolerance. See final_score_equivalence_check.json for the exact method(s), "
              "path(s), and magnitudes -- NOT hidden, documented explicitly below and in the written report. ***")
    else:
        print("[run_efficiency_benchmark] Final-score equivalence check PASSED for every method, both GPU paths.")
    print("[run_efficiency_benchmark] Proceeding to timing.")

    # =========================================================================
    # STEP 2: parameter counts
    # =========================================================================
    model_a_params = sum(p.numel() for p in model_a_full.backbone.parameters())
    probe_params = sum(p.numel() for p in probe1.parameters()) + sum(p.numel() for p in probe2.parameters())
    confidnet_params = cn_model.num_parameters()
    fs1_params = fs1_model.num_parameters()
    fs2_params = fs2_model.num_parameters()
    fs3_params = fs3_model.num_parameters()
    assert probe_params == 500
    assert confidnet_params == 507_601
    assert fs1_params == fs2_params == fs3_params == 6025, "V1/V2/V3 must have identical parameter counts (same class reused)"
    print(f"[run_efficiency_benchmark] Params: model_a={model_a_params}, probes={probe_params}, "
          f"confidnet={confidnet_params}, fs1={fs1_params}, fs2={fs2_params}, fs3={fs3_params}")

    param_rows = [
        {"method": "model_a_alone", "head_only_params": 0, "additional_overhead_vs_model_a": 0, "total_active_params": model_a_params},
        {"method": "mcp", "head_only_params": 0, "additional_overhead_vs_model_a": 0, "total_active_params": model_a_params},
        {"method": "entropy", "head_only_params": 0, "additional_overhead_vs_model_a": 0, "total_active_params": model_a_params},
        {"method": "margin", "head_only_params": 0, "additional_overhead_vs_model_a": 0, "total_active_params": model_a_params},
        {"method": "confusion", "head_only_params": 0, "additional_overhead_vs_model_a": probe_params, "total_active_params": model_a_params + probe_params,
         "note": "0 LEARNED head params; 2 fixed scalar normalization constants (mean,std), not counted as parameters"},
        {"method": "confidnet", "head_only_params": confidnet_params, "additional_overhead_vs_model_a": confidnet_params, "total_active_params": model_a_params + confidnet_params},
        {"method": "full_v1", "head_only_params": fs1_params, "additional_overhead_vs_model_a": fs1_params + probe_params, "total_active_params": model_a_params + fs1_params + probe_params},
        {"method": "v2", "head_only_params": fs2_params, "additional_overhead_vs_model_a": fs2_params + probe_params, "total_active_params": model_a_params + fs2_params + probe_params},
        {"method": "v3", "head_only_params": fs3_params, "additional_overhead_vs_model_a": fs3_params + probe_params, "total_active_params": model_a_params + fs3_params + probe_params},
    ]
    for row in param_rows:
        row.setdefault("note", "")
    param_df = pd.DataFrame(param_rows)
    param_csv = RESULTS_DIR / "parameter_counts.csv"
    param_df.to_csv(param_csv, index=False)
    print(param_df.to_string(index=False))

    # =========================================================================
    # STEP 3: fixed input batches (existing detector_val image IDs only -- NOT final-test)
    # =========================================================================
    loader = get_cifar10_test_subset_loader(split.val_ids[:BATCH_SIZE], batch_size=BATCH_SIZE, download=False)
    images_b500, _labels = next(iter(loader))
    images_b500 = images_b500.to(device=device, dtype=torch.float32)
    images_b1 = images_b500[:1].clone()
    print(f"[run_efficiency_benchmark] Fixed input batches ready: b1={tuple(images_b1.shape)}, b500={tuple(images_b500.shape)} "
          f"(from detector_val image IDs, split.val_ids[:500] -- final-test IDs never touched).")

    # =========================================================================
    # STEP 4: detector-only shared cache (ONE untimed forward per batch size)
    # =========================================================================
    def build_detector_only_inputs(images: torch.Tensor) -> dict:
        with torch.no_grad():
            final_logits, acts = model_a_full(images)
            l1 = global_average_pool(acts["layer1"])
            l2 = global_average_pool(acts["layer2"])
            l3 = global_average_pool(acts["layer3"])
            p1_logits = probe1(l1)
            p2_logits = probe2(l2)
        return {"final_logits": final_logits, "l1": l1, "l2": l2, "l3": l3, "p1_logits": p1_logits, "p2_logits": p2_logits}

    cached_b1 = build_detector_only_inputs(images_b1)
    cached_b500 = build_detector_only_inputs(images_b500)

    def fs_features(cached: dict, mean_t: torch.Tensor, std_t: torch.Tensor) -> torch.Tensor:
        """`mean_t`/`std_t` MUST be the already-GPU-resident tensors preloaded
        above (fs{1,2,3}_mean_t / fs{1,2,3}_std_t) -- no CPU->GPU transfer
        happens in here, unlike an earlier version of this function.
        """
        repr_raw = gpu_inference.gpu_build_representation_features(cached["l1"], cached["l2"], cached["l3"])
        repr_std = gpu_inference.gpu_apply_standardization(repr_raw, mean_t, std_t)
        prob = gpu_inference.gpu_build_probability_features(cached["p1_logits"], cached["p2_logits"], cached["final_logits"])
        disagree = gpu_inference.gpu_build_disagreement_features(cached["p1_logits"], cached["p2_logits"], cached["final_logits"])
        return repr_std, prob, disagree

    def make_detector_only_methods(cached: dict) -> Dict[str, Callable[[], None]]:
        fl, p1l, p2l, l3 = cached["final_logits"], cached["p1_logits"], cached["p2_logits"], cached["l3"]
        return {
            "mcp": lambda: gpu_inference.gpu_mcp_score(fl),
            "entropy": lambda: gpu_inference.gpu_entropy_score(fl),
            "margin": lambda: gpu_inference.gpu_margin_score(fl),
            "confusion": lambda: gpu_inference.gpu_confusion_score(fl, [p1l, p2l], confusion_norm),
            "confidnet": lambda: cn_model.predicted_tcp(l3),
            "full_v1": lambda: fs1_model.failure_probability(*fs_features(cached, fs1_mean_t, fs1_std_t)),
            "v2": lambda: fs2_model.failure_probability(*fs_features(cached, fs2_mean_t, fs2_std_t), gpu_inference.gpu_mcp_anchor_logit(fl)),
            "v3": lambda: fs3_model.failure_probability(*fs_features(cached, fs3_mean_t, fs3_std_t)),
        }

    # =========================================================================
    # STEP 5: end-to-end closures (raw images in)
    # =========================================================================
    def make_end_to_end_methods(images: torch.Tensor) -> Dict[str, Callable[[], None]]:
        def run_full():
            # Used ONLY by V1/V2/V3, which genuinely need layer1+layer2+layer3.
            final_logits, acts = model_a_full(images)
            l1 = global_average_pool(acts["layer1"])
            l2 = global_average_pool(acts["layer2"])
            l3 = global_average_pool(acts["layer3"])
            p1_logits = probe1(l1)
            p2_logits = probe2(l2)
            return final_logits, l1, l2, l3, p1_logits, p2_logits

        def run_confusion_only():
            # Dedicated, minimal-hook path for SDN confusion: layer1+layer2
            # ONLY (model_a_layer12_only has no layer3 hook at all), and no
            # layer3 pooling -- confusion's formula never uses layer3.
            final_logits, acts = model_a_layer12_only(images)
            l1 = global_average_pool(acts["layer1"])
            l2 = global_average_pool(acts["layer2"])
            p1_logits = probe1(l1)
            p2_logits = probe2(l2)
            return final_logits, p1_logits, p2_logits

        def fs_e2e(mean_t: torch.Tensor, std_t: torch.Tensor):
            """`mean_t`/`std_t` MUST be the preloaded GPU tensors -- no
            per-call CPU->GPU transfer, matching fs_features() above."""
            fl, l1, l2, l3, p1l, p2l = run_full()
            repr_raw = gpu_inference.gpu_build_representation_features(l1, l2, l3)
            repr_std = gpu_inference.gpu_apply_standardization(repr_raw, mean_t, std_t)
            prob = gpu_inference.gpu_build_probability_features(p1l, p2l, fl)
            disagree = gpu_inference.gpu_build_disagreement_features(p1l, p2l, fl)
            return fl, repr_std, prob, disagree

        return {
            "model_a_alone": lambda: model_a_logits_only(images),
            "mcp": lambda: gpu_inference.gpu_mcp_score(model_a_logits_only(images)[0]),
            "entropy": lambda: gpu_inference.gpu_entropy_score(model_a_logits_only(images)[0]),
            "margin": lambda: gpu_inference.gpu_margin_score(model_a_logits_only(images)[0]),
            "confidnet": lambda: cn_model.predicted_tcp(global_average_pool(model_a_layer3_only(images)[1]["layer3"])),
            "confusion": lambda: (lambda fl, p1l, p2l: gpu_inference.gpu_confusion_score(fl, [p1l, p2l], confusion_norm))(*run_confusion_only()),
            "full_v1": lambda: (lambda fl, r, p, d: fs1_model.failure_probability(r, p, d))(*fs_e2e(fs1_mean_t, fs1_std_t)),
            "v2": lambda: (lambda fl, r, p, d: fs2_model.failure_probability(r, p, d, gpu_inference.gpu_mcp_anchor_logit(fl)))(*fs_e2e(fs2_mean_t, fs2_std_t)),
            "v3": lambda: (lambda fl, r, p, d: fs3_model.failure_probability(r, p, d))(*fs_e2e(fs3_mean_t, fs3_std_t)),
        }

    # =========================================================================
    # STEP 6: run all 4 blocks, interleaved + randomized within each
    # =========================================================================
    blocks = {
        "detector_only_batch1": (make_detector_only_methods(cached_b1), 1, REPEATS_B1),
        "detector_only_batch500": (make_detector_only_methods(cached_b500), BATCH_SIZE, REPEATS_B500),
        "end_to_end_batch1": (make_end_to_end_methods(images_b1), 1, REPEATS_B1),
        "end_to_end_batch500": (make_end_to_end_methods(images_b500), BATCH_SIZE, REPEATS_B500),
    }

    all_results = {}
    summary_rows = {"detector_only": [], "end_to_end": []}
    for block_name, (methods, bsz, reps) in blocks.items():
        print(f"[run_efficiency_benchmark] Running block '{block_name}' (batch={bsz}, repeats={reps}, "
              f"methods={list(methods.keys())}) ...")
        timing = time_interleaved(methods, repeats=reps, warmup=WARMUP, seed=SEED, device=device)
        all_results[block_name] = timing
        kind = "detector_only" if block_name.startswith("detector_only") else "end_to_end"
        for name, samples in timing["samples"].items():
            row = {"block": block_name, "method": name, "batch_size": bsz, **summarize_samples(samples, bsz)}
            summary_rows[kind].append(row)

    detector_only_df = pd.DataFrame(summary_rows["detector_only"])
    end_to_end_df = pd.DataFrame(summary_rows["end_to_end"])
    detector_csv = RESULTS_DIR / "detector_only_latency_throughput.csv"
    e2e_csv = RESULTS_DIR / "end_to_end_latency_throughput.csv"
    detector_only_df.to_csv(detector_csv, index=False)
    end_to_end_df.to_csv(e2e_csv, index=False)
    print(detector_only_df.to_string(index=False))
    print(end_to_end_df.to_string(index=False))

    # Derived: end-to-end overhead vs. model_a_alone (subtraction of two independently measured means)
    for block_name in ("end_to_end_batch1", "end_to_end_batch500"):
        base_mean = next(r["mean_seconds"] for r in summary_rows["end_to_end"] if r["block"] == block_name and r["method"] == "model_a_alone")
        for r in summary_rows["end_to_end"]:
            if r["block"] == block_name:
                r["overhead_vs_model_a_alone_seconds_DERIVED_BY_SUBTRACTION"] = r["mean_seconds"] - base_mean
    end_to_end_df = pd.DataFrame(summary_rows["end_to_end"])
    end_to_end_df.to_csv(e2e_csv, index=False)

    # Save raw samples + interleaving orders for full transparency/reproducibility
    raw_path = RESULTS_DIR / "raw_timing_samples.json"
    raw_path.write_text(json.dumps(
        {k: {"samples": v["samples"], "interleaving_order": v["interleaving_order"], "seed": v["seed"]} for k, v in all_results.items()},
        indent=2,
    ))

    # =========================================================================
    # STEP 7: V1 vs V3 statistical comparison (NOT an "indistinguishable" claim)
    # =========================================================================
    v1_v3_comparison = {}
    for block_name, timing in all_results.items():
        v1_samples = np.array(timing["samples"]["full_v1"])
        v3_samples = np.array(timing["samples"]["v3"])
        t_stat, t_p = scipy_stats.ttest_ind(v1_samples, v3_samples, equal_var=False)
        u_stat, u_p = scipy_stats.mannwhitneyu(v1_samples, v3_samples, alternative="two-sided")
        v1_v3_comparison[block_name] = {
            "v1_mean_seconds": float(v1_samples.mean()), "v3_mean_seconds": float(v3_samples.mean()),
            "mean_diff_v1_minus_v3_seconds": float(v1_samples.mean() - v3_samples.mean()),
            "welch_t_statistic": float(t_stat), "welch_t_pvalue": float(t_p),
            "mannwhitney_u_statistic": float(u_stat), "mannwhitney_pvalue": float(u_p),
            "alpha": 0.05,
            "reject_null_of_equal_means_at_alpha_0_05": bool(t_p < 0.05),
            "note": "Reports the test result as-is. Failing to reject H0 is NOT proof of equivalence; "
                    "rejecting H0 is NOT proof the difference is practically meaningful at this magnitude.",
        }
    v1_v3_path = RESULTS_DIR / "v1_vs_v3_statistical_comparison.json"
    v1_v3_path.write_text(json.dumps(v1_v3_comparison, indent=2))
    print(json.dumps(v1_v3_comparison, indent=2))

    # =========================================================================
    # STEP 8: figure -- detector-only ms/sample at batch=1, log scale
    # =========================================================================
    fig, ax = plt.subplots(figsize=(9, 5.5))
    b1_rows = [r for r in summary_rows["detector_only"] if r["block"] == "detector_only_batch1"]
    b1_rows.sort(key=lambda r: r["ms_per_sample_mean"])
    names = [r["method"] for r in b1_rows]
    values = [r["ms_per_sample_mean"] for r in b1_rows]
    errs = [r["ms_per_sample_std"] for r in b1_rows]
    ax.bar(names, values, yerr=errs, color="#1f77b4")
    ax.set_yscale("log")
    ax.set_ylabel("ms / sample (detector-only, batch=1, log scale)")
    ax.set_title("Detector-only single-image latency by method")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "detector_only_latency_batch1.png", dpi=150)
    plt.close(fig)

    # =========================================================================
    # Consolidated report
    # =========================================================================
    summary = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hardware": {"python_version": platform.python_version(), "torch_version": torch.__version__,
                     "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        "protocol": {
            "seed": SEED, "warmup_per_method": WARMUP, "repeats_batch1": REPEATS_B1, "repeats_batch500": REPEATS_B500,
            "batch_size": BATCH_SIZE,
            "precision": (
                "FP32 throughout, with ONE documented exception: FailSense V2's anchor clamp/log "
                "sub-step (failsense.gpu_inference.gpu_mcp_anchor_logit) is computed in float64, "
                "exactly mirroring failsense_v2.mcp_anchor_logit's own deliberate float64 computation "
                "near the MCP clamp boundary -- see gpu_inference.py's gpu_mcp_anchor_logit docstring "
                "for the full rationale. This affects only that one scalar-per-sample sub-step, not "
                "the softmax/max that produces MCP, and not any other method's computation."
            ),
            "synchronization": "torch.cuda.synchronize() before and after every single timed repetition",
            "interleaving": "methods run in a reproducibly-randomized (seed=42) order within each repeat-round, not method-by-method sequentially",
            "input_source": "detector_val image IDs (split.val_ids[:500]), pre-normalized and GPU-resident before any timed region; final-test IDs never accessed",
        },
        "gpu_feature_equivalence_check": {"passed": equivalence["all_passed"], "tolerance": equivalence["tolerance"], "file": str(RESULTS_DIR / "gpu_feature_construction_equivalence_check.json")},
        "gpu_final_score_equivalence_check": {
            "passed": final_score_check["all_passed"], "tolerance": final_score_check["tolerance"],
            "n_clean_samples": final_score_check["n_clean_samples"],
            "file": str(RESULTS_DIR / "final_score_equivalence_check.json"),
        },
        "parameter_counts": {"file": str(param_csv), "model_a_params": model_a_params, "probe_params": probe_params,
                              "confidnet_params": confidnet_params, "fs1_params": fs1_params, "fs2_params": fs2_params, "fs3_params": fs3_params},
        "v1_vs_v3_statistical_comparison": v1_v3_comparison,
        "results_files": {
            "parameter_counts_csv": str(param_csv), "detector_only_csv": str(detector_csv), "end_to_end_csv": str(e2e_csv),
            "raw_timing_samples_json": str(raw_path), "v1_vs_v3_comparison_json": str(v1_v3_path),
            "final_score_equivalence_json": str(RESULTS_DIR / "final_score_equivalence_check.json"),
            "figure": str(RESULTS_DIR / "detector_only_latency_batch1.png"),
        },
    }
    out_path = config.REPORTS_DIR / "failsense_efficiency_benchmark_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"[run_efficiency_benchmark] Wrote {out_path}")
    print("\n[run_efficiency_benchmark] Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
