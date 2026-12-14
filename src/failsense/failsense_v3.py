"""FailSense V3: feature-group dropout regularization on top of V1's
UNCHANGED architecture.

HYPOTHESIS BEING TESTED, NOT AN ESTABLISHED CAUSE: the ablation study
found that removing the probability/disagreement features was ASSOCIATED
with better unseen-corruption and clean-data generalization, and worse
seen-corruption generalization, relative to full V1. That study explicitly
could not separate "which features are present" from "how many parameters
the model has" as the explanation for this association, and it reported
the finding as correlational, not causal. The idea that full V1
"overfits through its probability/disagreement pathway to the 3
training-exposure corruption types" is therefore a HYPOTHESIS motivated by
that association, not a confirmed mechanism -- V3 is designed to PROBE
this hypothesis by discouraging reliance on those features during
training (while leaving the architecture's capacity unchanged, unlike the
ablation configs), not to apply an already-established fix for an
already-established cause. V3 keeps FailSense V1's architecture, loss,
optimizer, hyperparameters and checkpoint-selection criterion COMPLETELY
UNCHANGED -- reusing failsense_v1.FailSenseV1 directly, not a new class --
and modifies ONLY the training-time INPUT:

  - With probability 1/3, the 48-dim INTERMEDIATE representation
    (layer1+layer2) is replaced by its post-standardization training-set
    mean (== 0). Drawn independently per sample, per training step.
  - Independently of the above, with probability 1/3, BOTH the
    probability (30-dim) and disagreement (6-dim) groups are replaced by
    their training-set means TOGETHER, using a SINGLE SHARED Bernoulli
    draw per sample (never two independent draws for these two groups).
    This is deliberate, per review: disagreement is a deterministic
    function of the same probe1/probe2/final softmax values that make up
    the probability features, so masking them independently would let
    whichever one is NOT masked leak much of the other's "hidden"
    information straight back into the input, undermining the intended
    regularization. Coupling them into one shared draw closes that leak.
  - The FINAL-LAYER (layer3, 64-dim) representation is NEVER masked.

No masking at inference or during validation (including the per-epoch
validation pass used for checkpoint selection) -- this is a
training-time-only regularizer; the model always sees the full, real
148-dim input when evaluated or deployed, exactly as V1.

Mean-fill, not zero-fill, and NO rescaling: masked groups are replaced by
their UNCONDITIONAL training-set mean (for the representation group this
coincides with 0 after standardization; for probability/disagreement, two
new fixed vectors -- prob_mean_fill (30,), disagree_mean_fill (6,) -- are
computed once from detector_train and saved with the checkpoint,
alongside V1's existing representation standardization stats). No
inverted-dropout rescaling is applied anywhere: this is input
imputation/augmentation used only during training, not a stochastic gate
on a value whose expectation must be preserved under scaling, so there is
nothing to rescale -- behavior at inference (no masking at all) is simply
the "keep everything real" case, not a scaled average of training-time
behavior.

IMPORTANT, EXPLICITLY NOTED LIMITATION (per review -- not assumed away):
mean-filling one or more groups produces a FEATURE COMBINATION that is
not necessarily a point on the original joint feature manifold -- e.g. a
real image could never produce "layer1+2 at their population-mean
values" together with its OWN real layer3, probability and disagreement
features computed from that same image. The network is therefore
sometimes trained on synthetic, off-manifold combinations. This is the
same trade-off that underlies ordinary dropout's zeroed activations, but
it is flagged here explicitly rather than assumed benign.

RESULT FRAMING (per review, added after evaluation): across every
FailSense variant evaluated in this project (V1, V2, repr_only,
repr_prob, prob_disagree, V3), no single configuration dominates on all
three evaluation axes (clean, seen-corruption, unseen-corruption). V3
should be read as ONE POINT on that trade-off surface -- it improved AURC
on clean and unseen-corruption subsets relative to full V1, with a small
observed change on seen-corruption AURC, in the one run described below.
It is NOT shown to be an objectively optimal configuration: several other
methods (e.g. ConfidNet, repr_only) outperform it on specific subsets,
and nothing here establishes that this trade-off point is preferable to
those alternatives in general -- only that it is a different, measured
point on the same surface.

SINGLE-SEED LIMITATION: this experiment used exactly one random seed
(42, the project's established convention) for both the model's weight
initialization and every masking draw during training. The training run
was verified bit-for-bit REPRODUCIBLE under that same seed (identical
training curve, identical final checkpoint weights, identical empirical
masking rates -- see reports/failsense_v3_evaluation_summary.json's
"reproducibility" field), which confirms the implementation is
deterministic, NOT that the reported trade-off is stable across different
random initializations or masking sequences. No multi-seed repetition was
run, so the variance of this specific result across seeds is unknown.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn

from . import config
from .failsense_v1 import (
    DISAGREE_DIM,
    PROB_DIM,
    REPR_DIM,
    EpochMetrics,
    FailSenseTrainingResult,
    FailSenseV1,
    StandardizationStats,
    build_disagreement_features,
    build_probability_features,
    failsense_confidence,
    failsense_failure_score,
    split_features,
)

CHECKPOINT_PATH: Path = config.RUNTIME_DIR / "checkpoints" / "failsense_v3_best.pt"

MASK_PROB = 1.0 / 3.0          # shared across both maskable groups, per instructions -- single value, not tuned
INTERMEDIATE_REPR_DIM = 48      # layer1 (16) + layer2 (32); layer3 (64) is NEVER masked


@dataclass
class MeanFillStats:
    prob_mean_fill: np.ndarray      # (30,)
    disagree_mean_fill: np.ndarray  # (6,)


def fit_mean_fill_stats(train_cache) -> MeanFillStats:
    """Train-set mean of the RAW (unstandardized) probability and
    disagreement feature blocks -- fit on TRAINING data only, same
    convention as V1's representation standardization.
    """
    prob = build_probability_features(train_cache)
    disagree = build_disagreement_features(train_cache)
    return MeanFillStats(
        prob_mean_fill=prob.mean(axis=0).astype(np.float32),
        disagree_mean_fill=disagree.mean(axis=0).astype(np.float32),
    )


def apply_feature_group_masking(
    r: torch.Tensor, p: torch.Tensor, d: torch.Tensor,
    prob_fill: torch.Tensor, disagree_fill: torch.Tensor,
    mask_intermediate_repr: torch.Tensor, mask_prob_disagree: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure, deterministic masking given EXPLICIT boolean masks (one bool
    per sample in the batch) -- separated from the random draws so it can
    be unit-tested directly. `mask_intermediate_repr` controls ONLY the
    first 48 dims of `r` (layer1+2); the last 64 (layer3) are NEVER
    touched. `mask_prob_disagree` is a SINGLE shared mask applied to BOTH
    `p` and `d` together (never independently).
    """
    r_out = r.clone()
    r_out[mask_intermediate_repr, :INTERMEDIATE_REPR_DIM] = 0.0  # post-standardization train mean == 0

    p_out = p.clone()
    p_out[mask_prob_disagree] = prob_fill
    d_out = d.clone()
    d_out[mask_prob_disagree] = disagree_fill

    return r_out, p_out, d_out


def verify_masking_behavior(device: torch.device, n_samples: int = 200_000, tol: float = 0.01) -> dict:
    """Deterministic + statistical self-check of apply_feature_group_masking,
    run once before training. Verifies: (1) final-layer (last 64 of r) is
    NEVER altered regardless of mask_intermediate_repr; (2) intermediate
    (first 48 of r) is exactly 0 when masked, exactly the original value
    when not masked; (3) p and d are mean-filled EXACTLY TOGETHER (never
    one without the other) when mask_prob_disagree is True, and left
    exactly unchanged when False; (4) the empirical masking rate under
    random Bernoulli(1/3) draws is close to 1/3 for both groups; (5) the
    two groups' masks are drawn independently of EACH OTHER (their
    cross-correlation is near 0 -- "independent" here means the
    intermediate-repr mask and the prob+disagree mask don't depend on
    each other, NOT that prob and disagree are independent of each other,
    which they deliberately are not).
    """
    torch.manual_seed(12345)  # local, independent of the training seed -- a pure verification check
    r = torch.randn(n_samples, REPR_DIM, device=device)
    p = torch.rand(n_samples, PROB_DIM, device=device)
    d = torch.rand(n_samples, DISAGREE_DIM, device=device)
    prob_fill = torch.arange(1, PROB_DIM + 1, dtype=torch.float32, device=device)  # distinctive, nonzero values
    disagree_fill = torch.arange(1, DISAGREE_DIM + 1, dtype=torch.float32, device=device) * 10.0

    mask_repr = torch.rand(n_samples, device=device) < MASK_PROB
    mask_pd = torch.rand(n_samples, device=device) < MASK_PROB

    r_out, p_out, d_out = apply_feature_group_masking(r, p, d, prob_fill, disagree_fill, mask_repr, mask_pd)

    final_layer_untouched = torch.equal(r_out[:, INTERMEDIATE_REPR_DIM:], r[:, INTERMEDIATE_REPR_DIM:])
    intermediate_zero_when_masked = bool(torch.all(r_out[mask_repr, :INTERMEDIATE_REPR_DIM] == 0.0))
    intermediate_unchanged_when_not_masked = torch.equal(
        r_out[~mask_repr, :INTERMEDIATE_REPR_DIM], r[~mask_repr, :INTERMEDIATE_REPR_DIM]
    )

    p_filled_rows = torch.all(p_out == prob_fill, dim=1)
    d_filled_rows = torch.all(d_out == disagree_fill, dim=1)
    joint_masking_exact = bool(torch.equal(p_filled_rows, mask_pd) and torch.equal(d_filled_rows, mask_pd))
    p_unchanged_when_not_masked = torch.equal(p_out[~mask_pd], p[~mask_pd])
    d_unchanged_when_not_masked = torch.equal(d_out[~mask_pd], d[~mask_pd])

    empirical_rate_repr = float(mask_repr.float().mean())
    empirical_rate_pd = float(mask_pd.float().mean())
    rate_repr_ok = abs(empirical_rate_repr - MASK_PROB) < tol
    rate_pd_ok = abs(empirical_rate_pd - MASK_PROB) < tol

    corr = float(torch.corrcoef(torch.stack([mask_repr.float(), mask_pd.float()]))[0, 1])
    independence_ok = abs(corr) < 0.02

    result = {
        "n_samples": n_samples,
        "final_layer_never_altered": bool(final_layer_untouched),
        "intermediate_zero_when_masked": bool(intermediate_zero_when_masked),
        "intermediate_unchanged_when_not_masked": bool(intermediate_unchanged_when_not_masked),
        "prob_and_disagree_masked_exactly_jointly": joint_masking_exact,
        "prob_unchanged_when_not_masked": bool(p_unchanged_when_not_masked),
        "disagree_unchanged_when_not_masked": bool(d_unchanged_when_not_masked),
        "empirical_mask_rate_intermediate_repr": empirical_rate_repr,
        "empirical_mask_rate_prob_disagree": empirical_rate_pd,
        "target_mask_rate": MASK_PROB,
        "mask_rate_within_tolerance": bool(rate_repr_ok and rate_pd_ok),
        "cross_group_mask_correlation": corr,
        "cross_group_independence_ok": bool(independence_ok),
    }
    result["all_checks_passed"] = all([
        result["final_layer_never_altered"], result["intermediate_zero_when_masked"],
        result["intermediate_unchanged_when_not_masked"], result["prob_and_disagree_masked_exactly_jointly"],
        result["prob_unchanged_when_not_masked"], result["disagree_unchanged_when_not_masked"],
        result["mask_rate_within_tolerance"], result["cross_group_independence_ok"],
    ])
    return result


# --------------------------------------------------------------------------
# Checkpointing (adds mean-fill stats alongside V1's standardization stats)
# --------------------------------------------------------------------------
def save_checkpoint(model: FailSenseV1, standardization: StandardizationStats, mean_fill: MeanFillStats, extra: dict) -> Path:
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "standardization_mean": standardization.mean,
            "standardization_std": standardization.std,
            "prob_mean_fill": mean_fill.prob_mean_fill,
            "disagree_mean_fill": mean_fill.disagree_mean_fill,
            **extra,
        },
        CHECKPOINT_PATH,
    )
    return CHECKPOINT_PATH


def load_checkpoint(device: torch.device) -> Tuple[FailSenseV1, StandardizationStats, MeanFillStats]:
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    model = FailSenseV1().to(device)
    model.load_state_dict(ckpt["state_dict"])
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    stats = StandardizationStats(mean=ckpt["standardization_mean"], std=ckpt["standardization_std"])
    mean_fill = MeanFillStats(prob_mean_fill=ckpt["prob_mean_fill"], disagree_mean_fill=ckpt["disagree_mean_fill"])
    return model, stats, mean_fill


# --------------------------------------------------------------------------
# Training -- IDENTICAL hyperparameters, loss, optimizer and
# checkpoint-selection criterion to FailSense V1. The ONLY difference from
# failsense_v1.train_failsense is that training batches (not validation)
# have feature-group masking applied before the forward pass.
# --------------------------------------------------------------------------
def train_failsense_v3(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    val_features: np.ndarray,
    val_targets: np.ndarray,
    val_is_corrupted: np.ndarray,
    mean_fill: MeanFillStats,
    device: torch.device,
    max_epochs: int,
    patience: int,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
):
    from . import metrics as metrics_module

    torch.manual_seed(seed)
    model = FailSenseV1().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    r_train_np, p_train_np, d_train_np = split_features(train_features)
    R_train = torch.from_numpy(r_train_np).float().to(device)
    P_train = torch.from_numpy(p_train_np).float().to(device)
    D_train = torch.from_numpy(d_train_np).float().to(device)
    y_train = torch.from_numpy(train_targets).float().to(device)

    prob_fill = torch.from_numpy(mean_fill.prob_mean_fill).float().to(device)
    disagree_fill = torch.from_numpy(mean_fill.disagree_mean_fill).float().to(device)

    r_val_np, p_val_np, d_val_np = split_features(val_features)
    R_val = torch.from_numpy(r_val_np).float().to(device)
    P_val = torch.from_numpy(p_val_np).float().to(device)
    D_val = torch.from_numpy(d_val_np).float().to(device)
    y_val_np = val_targets

    val_clean_mask = ~val_is_corrupted
    val_corrupted_mask = val_is_corrupted

    n = R_train.shape[0]
    epochs_metrics = []
    best_val_aurc = float("inf")
    best_epoch = 0
    best_state = None
    epochs_since_best = 0
    early_stopped = False

    mask_log = {"total_samples": 0, "intermediate_masked": 0, "prob_disagree_masked": 0}

    start = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        total_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            r_b, p_b, d_b, yb = R_train[idx], P_train[idx], D_train[idx], y_train[idx]
            bsz = r_b.shape[0]

            mask_repr = torch.rand(bsz, device=device) < MASK_PROB
            mask_pd = torch.rand(bsz, device=device) < MASK_PROB
            r_b, p_b, d_b = apply_feature_group_masking(r_b, p_b, d_b, prob_fill, disagree_fill, mask_repr, mask_pd)

            mask_log["total_samples"] += bsz
            mask_log["intermediate_masked"] += int(mask_repr.sum().item())
            mask_log["prob_disagree_masked"] += int(mask_pd.sum().item())

            optimizer.zero_grad()
            logits = model(r_b, p_b, d_b)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * bsz
        train_bce = total_loss / n

        # Validation: NO masking (full, real features) -- same as V1.
        model.eval()
        with torch.no_grad():
            logits_val = model(R_val, P_val, D_val)
            failure_prob_val = torch.sigmoid(logits_val).cpu().numpy()

        def subset_metrics(mask):
            probs = failure_prob_val[mask]
            targets = y_val_np[mask]
            bce = float(-np.mean(targets * np.log(probs + 1e-12) + (1 - targets) * np.log(1 - probs + 1e-12)))
            fscore = failsense_failure_score(probs)
            conf = failsense_confidence(probs)
            return (
                bce,
                metrics_module.auroc(fscore, targets),
                metrics_module.auprc(fscore, targets),
                metrics_module.aurc(conf, targets),
            )

        bce_c, auroc_c, auprc_c, aurc_c = subset_metrics(val_corrupted_mask)
        bce_cl, auroc_cl, auprc_cl, aurc_cl = subset_metrics(val_clean_mask)

        is_best = aurc_c < best_val_aurc
        if is_best:
            best_val_aurc = aurc_c
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_since_best = 0
        else:
            epochs_since_best += 1

        epochs_metrics.append(
            EpochMetrics(
                epoch=epoch, train_bce=train_bce,
                val_bce_corrupted=bce_c, val_auroc_corrupted=auroc_c, val_auprc_corrupted=auprc_c, val_aurc_corrupted=aurc_c,
                val_bce_clean=bce_cl, val_auroc_clean=auroc_cl, val_auprc_clean=auprc_cl, val_aurc_clean=aurc_cl,
                is_best=is_best,
            )
        )

        if epochs_since_best >= patience:
            early_stopped = True
            break
    elapsed = time.time() - start

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    empirical_mask_rates = {
        "intermediate_repr": mask_log["intermediate_masked"] / mask_log["total_samples"],
        "prob_disagree": mask_log["prob_disagree_masked"] / mask_log["total_samples"],
        "target": MASK_PROB,
        "total_training_samples_seen": mask_log["total_samples"],
    }

    result = FailSenseTrainingResult(
        num_parameters=model.num_parameters(),
        epochs=epochs_metrics,
        max_epochs=max_epochs,
        patience=patience,
        best_epoch=best_epoch,
        best_val_aurc_corrupted=best_val_aurc,
        early_stopped=early_stopped,
        train_wall_time_seconds=elapsed,
        checkpoint_path="",
    )
    return model, result, empirical_mask_rates
