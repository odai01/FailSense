"""FailSense V2: MCP-anchored residual learning.

    failure_logit = logit(1 - MCP) + residual_network(features)
    failure_probability = sigmoid(failure_logit)

Motivation (from the generalization diagnostics on FailSense V1): under
the one unseen corruption type, V1's learned, unconstrained 148-dim ->
failure-probability mapping degraded WORSE than the simplest baseline
(MCP), because it had overfit a sign-specific relationship (probe/final
agreement correlating with correctness) that happens to invert outside
the 3 training-exposure corruption types. V2 anchors the output to MCP's
own failure proxy (1-MCP) -- the most robust of the 6 methods under the
unseen corruption -- and lets a small residual network LEARN ONLY A
CORRECTION on top of it. If the correction is unreliable (e.g. because
its inputs are far outside the training distribution), weight decay and
the zero-initialized output layer bias the network toward leaving the
MCP anchor alone rather than toward an unconstrained, possibly-inverted
guess.

Feature pipeline and branch architecture are REUSED, UNCHANGED, from
failsense_v1 (148-dim = 112 standardized representation + 30 raw
probability + 6 raw disagreement; same three-branch -> fusion -> output
shapes). FailSense V1 itself (module, checkpoint, results) is untouched
by this module -- nothing here imports anything beyond V1's pure feature
helpers and dataclasses.

Baseline (anchor) term: MCP (Hendrycks & Gimpel, 2017),
    MCP(x) = max_k softmax(final_logits(x))_k
"MCP-based failure score" = 1 - MCP (higher = more likely to fail, the
same orientation failsense.baselines.to_failure_score('mcp', ...) uses).
baseline_logit = logit(1 - MCP) = log((1-MCP)/MCP), with MCP clamped to
[eps, 1-eps] first for numerical stability (MCP can saturate at exactly
1.0 for a fully-confident softmax, which would otherwise make 1-MCP=0
and the log diverge). This is a CONSTANT per sample, computed directly
from Model A's own frozen final_logits -- no gradient flows through it,
it is simply added to the residual network's output before the loss.

Architecture (IDENTICAL shapes to FailSense V1, verified at the same
6,025-trainable-parameter count):
  representation branch: Linear(112, 32) + ReLU
  probability branch:     Linear(30, 16) + ReLU
  disagreement branch:    Linear(6, 8)  + ReLU
  concat -> 56
  fusion:                 Linear(56, 32) + ReLU
  output:                 Linear(32, 1)   (raw RESIDUAL logit; zero-initialized)

The output layer's weight and bias are explicitly zero-initialized, so
at construction (before any training step) residual_network(features)
== 0 for every input, and failure_logit == baseline_logit exactly --
i.e. a freshly constructed, untrained FailSenseV2 reproduces the
MCP-based failure score (1-MCP) exactly. This is asserted by
``verify_zero_residual_reproduces_mcp`` below and re-checked by the
training script before any optimizer step.

IMPORTANT CAVEAT (documented explicitly, per review): "epoch zero" (this
freshly-initialized, untrained state) is NEVER itself a candidate in the
checkpoint-selection loop inside ``train_failsense_v2`` -- that loop only
records/compares validation AURC AFTER each of epochs 1..N's gradient
updates (``best_val_aurc`` starts at +inf and is first compared against
epoch 1's result). So while epoch 1's selected checkpoint is close to the
anchor (little training has happened yet), the pure, untrained anchor
itself was never evaluated against epoch 1..N by the selection criterion
and never had a chance to "win" the selection. Do not read "best_epoch=1"
as evidence that the untrained anchor was compared and lost.

ALSO NOTE: zero-initializing the residual network GUARANTEES equality to
the MCP-based failure score ONLY at construction (epoch zero). It is a
constraint on initialization, not a theoretical guarantee of any kind
about the TRAINED model's performance relative to MCP -- nothing in this
architecture prevents gradient descent from moving the trained model's
performance below plain MCP's on some subset (and empirically, on the
unseen-corruption validation subset, it does: see
results/failsense/v2/failsense_v2_results.csv).

Target: failure_label (1 = Model A incorrect, 0 = correct) -- directly,
same as V1. Loss: unweighted BCEWithLogitsLoss. No dropout, no gating,
no clipping, no additional regularization beyond V1's existing AdamW
weight_decay -- per instructions, those are explicitly out of scope for
this version.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config
from .failsense_v1 import (  # reused, UNCHANGED feature pipeline
    DISAGREE_DIM,
    PROB_DIM,
    REPR_DIM,
    TOTAL_DIM,
    StandardizationStats,
    apply_standardization,
    build_all_features,
    build_disagreement_features,
    build_probability_features,
    build_representation_features,
    fit_standardization,
    split_features,
)

CHECKPOINT_PATH: Path = config.RUNTIME_DIR / "checkpoints" / "failsense_v2_best.pt"

# Numerical-stability clamp for logit(1-MCP): MCP in [0,1] can saturate at
# exactly 1.0 (or, in principle, 0.0), which would make log(0) diverge.
MCP_CLAMP_EPS = 1e-7


# --------------------------------------------------------------------------
# MCP anchor (baseline logit), computed directly from Model A's final_logits
# --------------------------------------------------------------------------
def mcp_from_final_logits(final_logits: np.ndarray) -> np.ndarray:
    """MCP = max_k softmax(final_logits)_k (Hendrycks & Gimpel, 2017).

    Reimplemented here (rather than imported from failsense.baselines) so
    this module's only dependency is failsense_v1's feature pipeline; the
    formula is identical to failsense.baselines.mcp_score and is
    cross-checked against it in scripts/train_failsense_v2.py.
    """
    logits = final_logits - np.max(final_logits, axis=-1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / np.sum(exp, axis=-1, keepdims=True)
    return np.max(probs, axis=-1).astype(np.float64)


def mcp_anchor_logit(mcp: np.ndarray, eps: float = MCP_CLAMP_EPS) -> np.ndarray:
    """logit(1 - MCP) = log((1-MCP)/MCP), numerically stabilized by clamping
    MCP away from {0, 1} before taking the log-ratio.
    """
    mcp_clamped = np.clip(mcp, eps, 1.0 - eps)
    failure_proxy = 1.0 - mcp_clamped  # in [eps, 1-eps] given the clamp above
    logit = np.log(failure_proxy) - np.log(mcp_clamped)
    return logit.astype(np.float32)


def compute_baseline_logit(cache) -> np.ndarray:
    """(N,) baseline (anchor) logit = logit(1 - MCP), built directly from a
    DetectorCacheResult's final_logits. Pure function of frozen Model A
    outputs -- never touches labels/failure_labels/corruption/severity.
    """
    mcp = mcp_from_final_logits(cache.final_logits)
    return mcp_anchor_logit(mcp)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class FailSenseV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.repr_branch = nn.Linear(REPR_DIM, 32)
        self.prob_branch = nn.Linear(PROB_DIM, 16)
        self.disagree_branch = nn.Linear(DISAGREE_DIM, 8)
        self.fusion = nn.Linear(32 + 16 + 8, 32)
        self.output = nn.Linear(32, 1)
        # Zero-init the output layer ONLY: at construction, residual_logit(..)
        # == 0 for every input, so forward(..) == baseline_logit exactly.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def residual_logit(self, repr_feat: torch.Tensor, prob_feat: torch.Tensor, disagree_feat: torch.Tensor) -> torch.Tensor:
        """The LEARNED CORRECTION term only (excludes the MCP anchor) -- used
        both inside forward() and directly for the residual magnitude/
        direction analysis.
        """
        r = F.relu(self.repr_branch(repr_feat))
        p = F.relu(self.prob_branch(prob_feat))
        d = F.relu(self.disagree_branch(disagree_feat))
        fused = F.relu(self.fusion(torch.cat([r, p, d], dim=1)))
        return self.output(fused).squeeze(-1)

    def forward(
        self, repr_feat: torch.Tensor, prob_feat: torch.Tensor, disagree_feat: torch.Tensor, baseline_logit: torch.Tensor
    ) -> torch.Tensor:
        return baseline_logit + self.residual_logit(repr_feat, prob_feat, disagree_feat)

    def failure_probability(
        self, repr_feat: torch.Tensor, prob_feat: torch.Tensor, disagree_feat: torch.Tensor, baseline_logit: torch.Tensor
    ) -> torch.Tensor:
        return torch.sigmoid(self.forward(repr_feat, prob_feat, disagree_feat, baseline_logit))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def failsense_v2_failure_score(failure_probability: np.ndarray) -> np.ndarray:
    """sigmoid(raw_output) IS already the failure score (higher = more likely to fail)."""
    return failure_probability


def failsense_v2_confidence(failure_probability: np.ndarray) -> np.ndarray:
    """1 - P(failure) (higher = more confident), for AURC/risk-coverage."""
    return 1.0 - failure_probability


def verify_zero_residual_reproduces_mcp(
    final_logits: np.ndarray, independent_mcp: np.ndarray, device: torch.device, tol: float = 1e-6
) -> dict:
    """Instantiates a FRESH, untrained FailSenseV2 and checks that its
    failure_probability output equals (1 - independent_mcp) for every
    sample -- i.e. that the zero-initialized residual network contributes
    exactly 0 at construction, regardless of the (arbitrary, non-zero-
    init-layer) random seed used for the other layers' weights (those
    layers are never reached, since ReLU(fused) still flows through the
    zero output layer -> residual_logit == 0 identically).

    STRENGTHENED vs. an earlier version of this check: the target is
    ``1 - independent_mcp``, where ``independent_mcp`` MUST be computed by
    the CALLER using an INDEPENDENTLY implemented formula on the ORIGINAL
    ``final_logits`` (e.g. ``failsense.baselines.mcp_score``), not derived
    from this module's own ``mcp_from_final_logits``/``mcp_anchor_logit``
    anchor computation. The baseline_logit fed to the model is still built
    internally here (via this module's own anchor formula, from the same
    ``final_logits``), so the check exercises and validates the FULL chain
    final_logits -> [this module's anchor] -> model -> sigmoid against a
    SEPARATE, independently-computed ground truth -- not merely that
    sigmoid and logit are algebraic inverses of each other (which the
    earlier version effectively reduced to, by comparing against
    sigmoid(baseline_logit) rather than against an externally-computed
    1-MCP).
    """
    baseline_logit = mcp_anchor_logit(mcp_from_final_logits(final_logits))
    model = FailSenseV2().to(device)
    model.eval()
    n = len(final_logits)
    # Feature values are irrelevant to the check (output layer is zero,
    # so residual_logit==0 for ANY input) -- use zeros for simplicity/speed.
    r = torch.zeros(n, REPR_DIM, device=device)
    p = torch.zeros(n, PROB_DIM, device=device)
    d = torch.zeros(n, DISAGREE_DIM, device=device)
    b = torch.from_numpy(baseline_logit).float().to(device)
    with torch.no_grad():
        residual = model.residual_logit(r, p, d).cpu().numpy()
        prob = model.failure_probability(r, p, d, b).cpu().numpy()
    target = 1.0 - np.asarray(independent_mcp, dtype=np.float64)  # independently computed, NOT derived from baseline_logit
    max_residual_abs = float(np.max(np.abs(residual)))
    max_diff = float(np.max(np.abs(prob.astype(np.float64) - target)))
    return {
        "max_abs_residual_at_init": max_residual_abs,
        "max_abs_diff_prob_vs_independent_1_minus_mcp": max_diff,
        "tolerance": tol,
        "passed": max_residual_abs < tol and max_diff < tol,
        "independent_mcp_source": "caller-supplied; expected to be failsense.baselines.mcp_score(final_logits)",
    }


# --------------------------------------------------------------------------
# Checkpointing (includes standardization stats, same convention as V1)
# --------------------------------------------------------------------------
def save_checkpoint(model: FailSenseV2, standardization: StandardizationStats, extra: dict) -> Path:
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "standardization_mean": standardization.mean,
            "standardization_std": standardization.std,
            **extra,
        },
        CHECKPOINT_PATH,
    )
    return CHECKPOINT_PATH


def load_checkpoint(device: torch.device) -> Tuple[FailSenseV2, StandardizationStats]:
    """Reload the saved FailSense V2 checkpoint AND its standardization stats, FROZEN."""
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    model = FailSenseV2().to(device)
    model.load_state_dict(ckpt["state_dict"])
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    stats = StandardizationStats(mean=ckpt["standardization_mean"], std=ckpt["standardization_std"])
    return model, stats


# --------------------------------------------------------------------------
# Training (early stopping on CORRUPTED-VALIDATION AURC, identical criterion
# and hyperparameters to FailSense V1 -- only the architecture/forward pass
# differs, via the added baseline_logit anchor term).
# --------------------------------------------------------------------------
@dataclass
class EpochMetrics:
    epoch: int
    train_bce: float
    val_bce_corrupted: float
    val_auroc_corrupted: float
    val_auprc_corrupted: float
    val_aurc_corrupted: float
    val_bce_clean: float
    val_auroc_clean: float
    val_auprc_clean: float
    val_aurc_clean: float
    is_best: bool  # lowest val_aurc_corrupted so far


@dataclass
class FailSenseV2TrainingResult:
    num_parameters: int
    epochs: List[EpochMetrics]
    max_epochs: int
    patience: int
    best_epoch: int
    best_val_aurc_corrupted: float
    early_stopped: bool
    train_wall_time_seconds: float
    checkpoint_path: str


def train_failsense_v2(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    train_baseline_logit: np.ndarray,
    val_features: np.ndarray,
    val_targets: np.ndarray,
    val_baseline_logit: np.ndarray,
    val_is_corrupted: np.ndarray,  # boolean mask into val arrays, True = corrupted (severity>0)
    device: torch.device,
    max_epochs: int,
    patience: int,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
):
    """AdamW, unweighted BCEWithLogitsLoss, early stopping on lowest
    CORRUPTED-validation AURC -- IDENTICAL hyperparameters/criterion to
    failsense_v1.train_failsense. The only functional difference is that
    the model's forward pass now takes an extra (constant, non-trainable)
    baseline_logit argument, which is sliced by the same batch indices as
    the other three feature tensors.
    """
    from . import metrics as metrics_module  # local import to avoid a module-level cycle with scripts

    torch.manual_seed(seed)
    model = FailSenseV2().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()  # unweighted

    r_train_np, p_train_np, d_train_np = split_features(train_features)
    R_train = torch.from_numpy(r_train_np).float().to(device)
    P_train = torch.from_numpy(p_train_np).float().to(device)
    D_train = torch.from_numpy(d_train_np).float().to(device)
    B_train = torch.from_numpy(train_baseline_logit).float().to(device)
    y_train = torch.from_numpy(train_targets).float().to(device)

    r_val_np, p_val_np, d_val_np = split_features(val_features)
    R_val = torch.from_numpy(r_val_np).float().to(device)
    P_val = torch.from_numpy(p_val_np).float().to(device)
    D_val = torch.from_numpy(d_val_np).float().to(device)
    B_val = torch.from_numpy(val_baseline_logit).float().to(device)
    y_val_np = val_targets

    val_clean_mask = ~val_is_corrupted
    val_corrupted_mask = val_is_corrupted

    n = R_train.shape[0]
    epochs_metrics: List[EpochMetrics] = []
    best_val_aurc = float("inf")
    best_epoch = 0
    best_state = None
    epochs_since_best = 0
    early_stopped = False

    start = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        total_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            r_b, p_b, d_b, b_b, yb = R_train[idx], P_train[idx], D_train[idx], B_train[idx], y_train[idx]

            optimizer.zero_grad()
            logits = model(r_b, p_b, d_b, b_b)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * yb.shape[0]
        train_bce = total_loss / n

        model.eval()
        with torch.no_grad():
            logits_val = model(R_val, P_val, D_val, B_val)
            failure_prob_val = torch.sigmoid(logits_val).cpu().numpy()

        def subset_metrics(mask):
            probs = failure_prob_val[mask]
            targets = y_val_np[mask]
            bce = float(-np.mean(targets * np.log(probs + 1e-12) + (1 - targets) * np.log(1 - probs + 1e-12)))
            fscore = failsense_v2_failure_score(probs)
            conf = failsense_v2_confidence(probs)
            auroc = metrics_module.auroc(fscore, targets)
            auprc = metrics_module.auprc(fscore, targets)
            aurc = metrics_module.aurc(conf, targets)
            return bce, auroc, auprc, aurc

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

    result = FailSenseV2TrainingResult(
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
    return model, result
