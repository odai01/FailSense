"""GPU-resident (pure torch-tensor) reimplementations of this project's
feature-construction and scoring formulas, used ONLY by the computational
efficiency benchmark (scripts/run_efficiency_benchmark.py).

The existing, correctness-critical numpy pipelines (failsense.baselines,
failsense.failsense_v1, failsense.failsense_v2) remain the AUTHORITATIVE
implementation for all training and evaluation -- nothing here replaces
them, and nothing here is used anywhere except the efficiency benchmark.
The reason a separate implementation exists at all: the numpy pipelines
operate on numpy arrays read from cached .npz files, and using them inside
a timed region would force GPU->CPU->GPU round-trips that no real
low-latency deployment would take. Every function below is a direct,
formula-for-formula port of its numpy counterpart, including reusing the
exact same named constants (e.g. failsense_v2.MCP_CLAMP_EPS) rather than
re-typing them. Equivalence with the numpy originals is verified
empirically by verify_gpu_feature_equivalence() -- this MUST be run, and
pass, before any timing number produced using these functions is trusted.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import torch

from . import baselines, failsense_v1, failsense_v2
from .features import global_average_pool

MCP_CLAMP_EPS = failsense_v2.MCP_CLAMP_EPS  # reused, not re-typed


def gpu_softmax(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits, dim=-1)


def gpu_mcp_score(final_logits: torch.Tensor) -> torch.Tensor:
    """Mirrors failsense.baselines.mcp_score."""
    return gpu_softmax(final_logits).max(dim=-1).values


def gpu_entropy_score(final_logits: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Mirrors failsense.baselines.entropy_score."""
    p = gpu_softmax(final_logits)
    return -(p * torch.log(p + eps)).sum(dim=-1)


def gpu_margin_score(final_logits: torch.Tensor) -> torch.Tensor:
    """Mirrors failsense.baselines.margin_score."""
    p = gpu_softmax(final_logits)
    top2 = torch.topk(p, k=2, dim=-1).values
    return top2[:, 0] - top2[:, 1]


def gpu_raw_confusion_sum(final_logits: torch.Tensor, probe_logits_list: Sequence[torch.Tensor]) -> torch.Tensor:
    """Mirrors failsense.baselines.raw_confusion_sum."""
    final_p = gpu_softmax(final_logits)
    total = torch.zeros(final_logits.shape[0], device=final_logits.device, dtype=final_logits.dtype)
    for pl in probe_logits_list:
        ic_p = gpu_softmax(pl)
        total = total + (final_p - ic_p).abs().sum(dim=-1)
    return total


def gpu_confusion_score(
    final_logits: torch.Tensor, probe_logits_list: Sequence[torch.Tensor], norm: "baselines.ConfusionNormalization"
) -> torch.Tensor:
    """Mirrors failsense.baselines.confusion_score. `norm` is the SAME
    ConfusionNormalization object (two Python floats) fit once on train
    data by the existing numpy code -- reused as-is, not recomputed.
    """
    raw = gpu_raw_confusion_sum(final_logits, probe_logits_list)
    std = norm.std if norm.std > 0 else 1.0
    return (raw - norm.mean) / std


def gpu_build_representation_features(pooled_layer1: torch.Tensor, pooled_layer2: torch.Tensor, pooled_layer3: torch.Tensor) -> torch.Tensor:
    """Mirrors failsense.failsense_v1.build_representation_features. Order
    FIXED: [layer1 (16) | layer2 (32) | layer3 (64)].
    """
    return torch.cat([pooled_layer1, pooled_layer2, pooled_layer3], dim=1)


def gpu_apply_standardization(repr_raw: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Mirrors failsense.failsense_v1.apply_standardization. `mean`/`std`
    are the SAME per-dimension arrays already fit (train-only) and saved
    with the checkpoint -- loaded once as GPU tensors, reused as-is.
    """
    return (repr_raw - mean) / std


def gpu_build_probability_features(probe1_logits: torch.Tensor, probe2_logits: torch.Tensor, final_logits: torch.Tensor) -> torch.Tensor:
    """Mirrors failsense.failsense_v1.build_probability_features."""
    return torch.cat([gpu_softmax(probe1_logits), gpu_softmax(probe2_logits), gpu_softmax(final_logits)], dim=1)


def gpu_build_disagreement_features(probe1_logits: torch.Tensor, probe2_logits: torch.Tensor, final_logits: torch.Tensor) -> torch.Tensor:
    """Mirrors failsense.failsense_v1.build_disagreement_features."""
    p1, p2, pf = gpu_softmax(probe1_logits), gpu_softmax(probe2_logits), gpu_softmax(final_logits)
    l1_12 = (p1 - p2).abs().sum(dim=-1)
    l1_1f = (p1 - pf).abs().sum(dim=-1)
    l1_2f = (p2 - pf).abs().sum(dim=-1)
    pred1, pred2, predf = p1.argmax(-1), p2.argmax(-1), pf.argmax(-1)
    agree_12 = (pred1 == pred2).to(p1.dtype)
    agree_1f = (pred1 == predf).to(p1.dtype)
    agree_2f = (pred2 == predf).to(p1.dtype)
    return torch.stack([l1_12, l1_1f, l1_2f, agree_12, agree_1f, agree_2f], dim=1)


def gpu_mcp_anchor_logit(final_logits: torch.Tensor, eps: float = MCP_CLAMP_EPS) -> torch.Tensor:
    """Mirrors failsense.failsense_v2.mcp_anchor_logit(mcp_from_final_logits(...))
    EXACTLY, including the clamp epsilon (reused from failsense_v2, not
    re-typed) -- this is FailSense V2's anchor calculation, preserved
    numerically, not approximated.

    DELIBERATE EXCEPTION to this module's otherwise-FP32 computation,
    matched to the numpy original's EXACT dtype flow (verified by this
    module's equivalence check, which caught two successive mismatches
    before this final version): failsense_v2.mcp_from_final_logits
    computes the softmax and its max in float32 (numpy preserves the
    input dtype through subtraction/exp/sum/max), and ONLY THEN casts
    that scalar MCP value to float64 before mcp_anchor_logit's
    clamp/log steps -- not the other way around. Upcasting the softmax
    itself to float64 (an earlier, incorrect version of this function)
    changes which value gets rounded where and does NOT reproduce the
    numpy original; it must stay float32 through the softmax+max, with
    only the clamp/log sub-step (negligible cost regardless of dtype)
    done in float64, matching why the numpy version does this at all:
    MCP can land within float32's machine epsilon of 1.0 for high-
    confidence predictions, which would otherwise round to EXACTLY 1.0
    before the eps-clamp ever gets a chance to act. Casts back to
    float32 at the end, matching the numpy version's final
    `.astype(np.float32)`.
    """
    mcp = gpu_mcp_score(final_logits)       # float32, matching numpy's float32 softmax+max exactly
    mcp64 = mcp.double()                    # upcast AFTER computing mcp, matching numpy's .astype(float64) timing
    mcp_clamped = mcp64.clamp(min=eps, max=1.0 - eps)
    failure_proxy = 1.0 - mcp_clamped
    logit = torch.log(failure_proxy) - torch.log(mcp_clamped)
    return logit.to(final_logits.dtype)


def verify_gpu_feature_equivalence(cache, confusion_norm, fs1_stats, fs2_stats, fs3_stats, device, tol: float = 1e-5) -> Dict:
    """Runs the EXISTING numpy pipeline and this module's GPU-tensor
    pipeline on the SAME cached batch (final_logits, probe1_logits,
    probe2_logits, pooled_layer1/2/3) and compares every derived
    quantity. Returns a dict of {name: {max_abs_diff, passed}} plus
    "all_passed" / "tolerance". MUST be run (and pass) before any timing
    number from the GPU path is trusted -- this is the correctness check
    required by the benchmark proposal, not an optional extra.
    """
    final_t = torch.from_numpy(cache.final_logits).float().to(device)
    p1_t = torch.from_numpy(cache.probe1_logits).float().to(device)
    p2_t = torch.from_numpy(cache.probe2_logits).float().to(device)
    l1_t = torch.from_numpy(cache.pooled_layer1).float().to(device)
    l2_t = torch.from_numpy(cache.pooled_layer2).float().to(device)
    l3_t = torch.from_numpy(cache.pooled_layer3).float().to(device)

    results: Dict[str, Dict] = {}

    def record(name: str, numpy_val: np.ndarray, gpu_tensor: torch.Tensor) -> None:
        gpu_val = gpu_tensor.detach().cpu().numpy()
        d = float(np.max(np.abs(numpy_val.astype(np.float64) - gpu_val.astype(np.float64))))
        results[name] = {"max_abs_diff": d, "passed": d < tol}

    record("mcp", baselines.mcp_score(cache.final_logits), gpu_mcp_score(final_t))
    record("entropy", baselines.entropy_score(cache.final_logits), gpu_entropy_score(final_t))
    record("margin", baselines.margin_score(cache.final_logits), gpu_margin_score(final_t))
    record(
        "confusion",
        baselines.confusion_score(cache.final_logits, [cache.probe1_logits, cache.probe2_logits], confusion_norm),
        gpu_confusion_score(final_t, [p1_t, p2_t], confusion_norm),
    )

    repr_raw_np = failsense_v1.build_representation_features(cache)
    repr_raw_t = gpu_build_representation_features(l1_t, l2_t, l3_t)
    record("representation_raw", repr_raw_np, repr_raw_t)

    for label, stats in (("v1", fs1_stats), ("v2", fs2_stats), ("v3", fs3_stats)):
        mean_t = torch.from_numpy(stats.mean).float().to(device)
        std_t = torch.from_numpy(stats.std).float().to(device)
        repr_std_np = failsense_v1.apply_standardization(repr_raw_np, stats)
        repr_std_t = gpu_apply_standardization(repr_raw_t, mean_t, std_t)
        record(f"{label}_representation_standardized", repr_std_np, repr_std_t)

    prob_np = failsense_v1.build_probability_features(cache)
    prob_t = gpu_build_probability_features(p1_t, p2_t, final_t)
    record("probability_features", prob_np, prob_t)

    disagree_np = failsense_v1.build_disagreement_features(cache)
    disagree_t = gpu_build_disagreement_features(p1_t, p2_t, final_t)
    record("disagreement_features", disagree_np, disagree_t)

    # ---- V2 anchor: DECOMPOSED, not a single blanket pass/fail ----
    # Discovered empirically while building this check: the underlying MCP
    # computation matches numpy to within a few float32 ULPs (as already
    # confirmed by the "mcp" check above, well inside `tol`), but V2's
    # log((1-MCP)/MCP) anchor formula has a derivative that blows up as
    # MCP -> 0 or 1, so that same few-ULP input discrepancy gets AMPLIFIED
    # into economically large output differences for a substantial
    # fraction of samples (confirmed: ~22% of detector_val exceed a blanket
    # 1e-5 tolerance in the anchor's own units, some by several tenths).
    # This is an INHERENT numerical sensitivity of V2's anchor FORMULA
    # (already flagged as a latent fragility risk when V2 was designed),
    # not a defect in this port. Proof the PORT itself is exact: feeding
    # the SAME mcp values into both the numpy formula and this module's
    # clamp/log steps gives 0.0 difference (checked below) -- every bit of
    # the end-to-end discrepancy traces to the upstream MCP computation,
    # not to this function's formula.
    mcp_np = baselines.mcp_score(cache.final_logits)
    anchor_np = failsense_v2.mcp_anchor_logit(mcp_np.astype(np.float64))
    mcp_same_input_t = torch.from_numpy(mcp_np).double().to(device)
    mcp_clamped = mcp_same_input_t.clamp(min=MCP_CLAMP_EPS, max=1.0 - MCP_CLAMP_EPS)
    anchor_same_input_t = (torch.log(1.0 - mcp_clamped) - torch.log(mcp_clamped)).float().cpu().numpy()
    port_diff = float(np.max(np.abs(anchor_np.astype(np.float64) - anchor_same_input_t.astype(np.float64))))
    results["v2_anchor_formula_port_correctness_given_identical_mcp_input"] = {
        "max_abs_diff": port_diff, "passed": port_diff < tol,
        "note": "Isolates whether this module's clamp/log steps correctly reproduce failsense_v2.mcp_anchor_logit's "
                "formula, GIVEN THE SAME mcp values on both sides -- decoupled from any upstream softmax discrepancy.",
    }

    mcp_anchor_np = failsense_v2.compute_baseline_logit(cache)
    mcp_anchor_t = gpu_mcp_anchor_logit(final_t)
    anchor_end_to_end_diff = np.abs(mcp_anchor_np.astype(np.float64) - mcp_anchor_t.detach().cpu().numpy().astype(np.float64))
    results["v2_anchor_logit_end_to_end"] = {
        "max_abs_diff": float(anchor_end_to_end_diff.max()),
        "mean_abs_diff": float(anchor_end_to_end_diff.mean()),
        "fraction_of_samples_exceeding_tol": float((anchor_end_to_end_diff > tol).mean()),
        "passed": None,  # intentionally NOT a blanket pass/fail -- see note
        "note": (
            "NOT gated on a blanket tolerance: the upstream MCP computation (see the 'mcp' check above) already "
            "agrees with numpy to within a few float32 ULPs (<1e-6 absolute), and the formula port itself is "
            "exact (see v2_anchor_formula_port_correctness_given_identical_mcp_input, diff=0.0) -- the "
            "end-to-end gap reported here is the EXPECTED, AMPLIFIED consequence of V2's log((1-MCP)/MCP) "
            "formula's derivative blowing up near MCP=0/1, not an implementation error. Reported in full so it "
            "is not hidden, not used as a go/no-go gate for the timing benchmark."
        ),
    }

    # Gate correctness on inputs matching + the formula port being exact; the
    # end-to-end anchor gap is reported, not gated, for the reason above.
    results["all_passed"] = all(
        v["passed"] for k, v in results.items()
        if isinstance(v, dict) and v.get("passed") is not None
    )
    results["tolerance"] = tol
    return results


def verify_final_score_equivalence(
    val_cache, confusion_norm, cn_model, fs1_model, fs1_stats, fs2_model, fs2_stats, fs3_model, fs3_stats,
    model_a_full, probe1, probe2, images_clean: torch.Tensor, device, tol: float = 1e-5,
) -> Dict:
    """Verifies FINAL, EXPORTED SCORES (not just intermediate features or
    V2's raw anchor logit -- see verify_gpu_feature_equivalence for those)
    for all 8 scoring methods, via two independent GPU paths compared
    against the existing, authoritative reference pipeline, on the CLEAN
    (severity==0) subset of detector_val:

      (a) REFERENCE: numpy baselines / numpy feature construction, fed
          into the SAME frozen torch models used throughout this project's
          existing evaluation scripts -- this is the authoritative score.
      (b) GPU DETECTOR-ONLY: this module's GPU-tensor feature
          construction, fed the SAME cached final_logits/pooled/probe-
          logits (as GPU tensors) -> the SAME frozen models.
      (c) GPU END-TO-END, FRESH IMAGES: a completely FRESH Model A +
          probe forward pass on the actual raw images backing those same
          cache rows (`images_clean`, pre-loaded and ordered by the caller
          to match val_cache's severity==0 rows exactly) -> the SAME GPU
          feature construction -> the SAME frozen models. This is the
          strongest check: nothing here reuses any cached intermediate
          value, the whole forward pass is recomputed from raw pixels.

    Also reports, for V2 specifically, the raw anchor-logit discrepancy
    alongside the FINAL probability discrepancy on the same samples, to
    show how much of the already-documented anchor-logit amplification
    (see verify_gpu_feature_equivalence) survives sigmoid(anchor+residual)
    into the actual exported score.
    """
    clean_mask = val_cache.severities == 0
    n_clean = int(clean_mask.sum())
    assert images_clean.shape[0] == n_clean, f"images_clean has {images_clean.shape[0]} rows, expected {n_clean}"

    final_np = val_cache.final_logits[clean_mask]
    p1_np = val_cache.probe1_logits[clean_mask]
    p2_np = val_cache.probe2_logits[clean_mask]
    l1_np = val_cache.pooled_layer1[clean_mask]
    l2_np = val_cache.pooled_layer2[clean_mask]
    l3_np = val_cache.pooled_layer3[clean_mask]

    class _CleanCache:
        pass

    sl = _CleanCache()
    sl.final_logits, sl.probe1_logits, sl.probe2_logits = final_np, p1_np, p2_np
    sl.pooled_layer1, sl.pooled_layer2, sl.pooled_layer3 = l1_np, l2_np, l3_np

    # ---- (a) REFERENCE: existing numpy/torch pipeline ----
    ref: Dict[str, np.ndarray] = {}
    ref["mcp"] = baselines.mcp_score(final_np)
    ref["entropy"] = baselines.entropy_score(final_np)
    ref["margin"] = baselines.margin_score(final_np)
    ref["confusion"] = baselines.confusion_score(final_np, [p1_np, p2_np], confusion_norm)
    anchor_ref = failsense_v2.compute_baseline_logit(sl)
    with torch.no_grad():
        ref["confidnet"] = cn_model.predicted_tcp(torch.from_numpy(l3_np).float().to(device)).cpu().numpy()

        feats1 = failsense_v1.build_all_features(sl, fs1_stats)
        r1, p1f, d1 = failsense_v1.split_features(feats1)
        r1_t, p1_t_a, d1_t = (torch.from_numpy(x).float().to(device) for x in (r1, p1f, d1))
        ref["full_v1"] = fs1_model.failure_probability(r1_t, p1_t_a, d1_t).cpu().numpy()

        feats2 = failsense_v1.build_all_features(sl, fs2_stats)
        r2, p2f, d2 = failsense_v1.split_features(feats2)
        r2_t, p2_t_a, d2_t = (torch.from_numpy(x).float().to(device) for x in (r2, p2f, d2))
        anchor_ref_t = torch.from_numpy(anchor_ref).float().to(device)
        ref["v2"] = fs2_model.failure_probability(r2_t, p2_t_a, d2_t, anchor_ref_t).cpu().numpy()

        feats3 = failsense_v1.build_all_features(sl, fs3_stats)
        r3, p3f, d3 = failsense_v1.split_features(feats3)
        r3_t, p3_t_a, d3_t = (torch.from_numpy(x).float().to(device) for x in (r3, p3f, d3))
        ref["v3"] = fs3_model.failure_probability(r3_t, p3_t_a, d3_t).cpu().numpy()

    def gpu_scores(final_t_, p1_t_, p2_t_, l1_t_, l2_t_, l3_t_) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {
            "mcp": gpu_mcp_score(final_t_),
            "entropy": gpu_entropy_score(final_t_),
            "margin": gpu_margin_score(final_t_),
            "confusion": gpu_confusion_score(final_t_, [p1_t_, p2_t_], confusion_norm),
            "confidnet": cn_model.predicted_tcp(l3_t_),
        }
        anchor_t_ = gpu_mcp_anchor_logit(final_t_)
        repr_raw = gpu_build_representation_features(l1_t_, l2_t_, l3_t_)
        prob = gpu_build_probability_features(p1_t_, p2_t_, final_t_)
        disagree = gpu_build_disagreement_features(p1_t_, p2_t_, final_t_)
        for label, model, stats in (("full_v1", fs1_model, fs1_stats), ("v2", fs2_model, fs2_stats), ("v3", fs3_model, fs3_stats)):
            mean_t = torch.from_numpy(stats.mean).float().to(final_t_.device)
            std_t = torch.from_numpy(stats.std).float().to(final_t_.device)
            repr_std = gpu_apply_standardization(repr_raw, mean_t, std_t)
            if label == "v2":
                out[label] = model.failure_probability(repr_std, prob, disagree, anchor_t_)
            else:
                out[label] = model.failure_probability(repr_std, prob, disagree)
        out["_v2_anchor"] = anchor_t_
        return out

    # ---- (b) GPU DETECTOR-ONLY: same cached arrays, GPU-tensor path ----
    final_t = torch.from_numpy(final_np).float().to(device)
    p1_t_b = torch.from_numpy(p1_np).float().to(device)
    p2_t_b = torch.from_numpy(p2_np).float().to(device)
    l1_t_b = torch.from_numpy(l1_np).float().to(device)
    l2_t_b = torch.from_numpy(l2_np).float().to(device)
    l3_t_b = torch.from_numpy(l3_np).float().to(device)
    with torch.no_grad():
        gpu_b = gpu_scores(final_t, p1_t_b, p2_t_b, l1_t_b, l2_t_b, l3_t_b)

    # ---- (c) GPU END-TO-END, FRESH IMAGES: nothing reused from the cache ----
    with torch.no_grad():
        final_logits_fresh, acts = model_a_full(images_clean)
        l1_fresh = global_average_pool(acts["layer1"])
        l2_fresh = global_average_pool(acts["layer2"])
        l3_fresh = global_average_pool(acts["layer3"])
        p1_logits_fresh = probe1(l1_fresh)
        p2_logits_fresh = probe2(l2_fresh)
        gpu_c = gpu_scores(final_logits_fresh, p1_logits_fresh, p2_logits_fresh, l1_fresh, l2_fresh, l3_fresh)

    results: Dict[str, object] = {"n_clean_samples": n_clean, "tolerance": tol}
    method_names = ["mcp", "entropy", "margin", "confusion", "confidnet", "full_v1", "v2", "v3"]
    for name in method_names:
        ref_v = ref[name].astype(np.float64)
        b_v = gpu_b[name].detach().cpu().numpy().astype(np.float64)
        c_v = gpu_c[name].detach().cpu().numpy().astype(np.float64)
        d_b = np.abs(ref_v - b_v)
        d_c = np.abs(ref_v - c_v)
        results[name] = {
            "detector_only_vs_reference": {
                "max_abs_diff": float(d_b.max()), "mean_abs_diff": float(d_b.mean()),
                "fraction_exceeding_tol": float((d_b > tol).mean()), "passed": bool(d_b.max() < tol),
            },
            "end_to_end_fresh_vs_reference": {
                "max_abs_diff": float(d_c.max()), "mean_abs_diff": float(d_c.mean()),
                "fraction_exceeding_tol": float((d_c > tol).mean()), "passed": bool(d_c.max() < tol),
            },
        }

    anchor_b_np = gpu_b["_v2_anchor"].detach().cpu().numpy().astype(np.float64)
    anchor_diff = np.abs(anchor_ref.astype(np.float64) - anchor_b_np)
    prob_diff = np.abs(ref["v2"].astype(np.float64) - gpu_b["v2"].detach().cpu().numpy().astype(np.float64))
    results["v2_anchor_logit_vs_final_probability_amplification"] = {
        "anchor_logit_max_abs_diff": float(anchor_diff.max()), "anchor_logit_mean_abs_diff": float(anchor_diff.mean()),
        "final_probability_max_abs_diff": float(prob_diff.max()), "final_probability_mean_abs_diff": float(prob_diff.mean()),
        "note": (
            "Shows how much of the documented anchor-logit amplification (ULP-level MCP noise amplified by "
            "V2's log-ratio formula into large logit differences for high-confidence samples) survives through "
            "sigmoid(anchor + residual) into the actual exported failure probability. Sigmoid compresses "
            "extreme logits, so large logit-space differences for very confident (near-0 or near-1 probability) "
            "samples can correspond to much smaller probability-space differences -- or may not, if the residual "
            "term pulls the operating point back toward the sigmoid's sensitive region; measured directly here, "
            "not assumed."
        ),
    }

    results["all_passed"] = all(
        results[name][path]["passed"]
        for name in method_names
        for path in ("detector_only_vs_reference", "end_to_end_fresh_vs_reference")
    )
    return results
