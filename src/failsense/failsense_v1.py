"""FailSense V1: the project's own failure-detection architecture.

Combines, for each sample: (a) Model A's internal representations at
three depths, (b) the three classifiers' (probe1, probe2, Model A final)
full softmax distributions, and (c) pairwise disagreement between those
three classifiers -- fused through a small learned network, trained
end-to-end to predict the binary failure label directly (NOT TCP, NOT a
confidence score -- this is the one architectural difference from
ConfidNet/the probes: FailSense's target is the failure label itself).

Feature layout (148 total), FIXED AND DOCUMENTED ORDER (must match
between training and evaluation -- verified by assertion wherever
features are built):

  representation (112, STANDARDIZED using TRAIN-set stats only):
    [ pooled_layer1 (16) | pooled_layer2 (32) | pooled_layer3 (64) ]

  probability (30, RAW softmax, unchanged):
    [ softmax(probe1_logits) (10) | softmax(probe2_logits) (10) | softmax(final_logits) (10) ]

  disagreement (6, RAW, unchanged):
    [ L1(probe1,probe2) | L1(probe1,final) | L1(probe2,final)
      | agree(probe1,probe2) | agree(probe1,final) | agree(probe2,final) ]
    where L1(A,B) = sum(|softmax_A - softmax_B|) and agree(A,B) = 1.0 if
    argmax(A)==argmax(B) else 0.0 (a float, not bool, so it concatenates
    cleanly with the L1 distances).

Architecture (exactly as specified, verified against the expected
6,025-trainable-parameter count before any training):
  representation branch: Linear(112, 32) + ReLU
  probability branch:     Linear(30, 16) + ReLU
  disagreement branch:    Linear(6, 8)  + ReLU
  concat -> 56
  fusion:                 Linear(56, 32) + ReLU
  output:                 Linear(32, 1)   (raw logit; sigmoid applied externally)

Target: failure_label (1 = Model A incorrect, 0 = correct) -- directly,
not TCP. Loss: unweighted BCEWithLogitsLoss. No dropout anywhere.

Orientation: sigmoid(raw_output) is a DIRECT ESTIMATE OF P(failure=1)
("failure probability"), the opposite convention from ConfidNet's
sigmoid(output)=P(correct). failure_score = sigmoid(output) (higher =
more likely to fail, already in the right orientation for AUROC/AUPRC);
confidence = 1 - sigmoid(output) (higher = more confident, for AURC).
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

CHECKPOINT_PATH: Path = config.RUNTIME_DIR / "checkpoints" / "failsense_v1_best.pt"

REPR_DIM = 112
PROB_DIM = 30
DISAGREE_DIM = 6
TOTAL_DIM = REPR_DIM + PROB_DIM + DISAGREE_DIM  # 148


def _softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(logits)
    return exp / np.sum(exp, axis=-1, keepdims=True)


# --------------------------------------------------------------------------
# Feature construction (pure numpy; operates directly on DetectorCacheResult)
# --------------------------------------------------------------------------
def build_representation_features(cache) -> np.ndarray:
    """(N, 112) = [pooled_layer1 (16) | pooled_layer2 (32) | pooled_layer3 (64)]. UNSTANDARDIZED."""
    feats = np.concatenate([cache.pooled_layer1, cache.pooled_layer2, cache.pooled_layer3], axis=1)
    assert feats.shape[1] == REPR_DIM, f"Expected {REPR_DIM}-dim representation features, got {feats.shape[1]}"
    return feats.astype(np.float32)


def build_probability_features(cache) -> np.ndarray:
    """(N, 30) = [softmax(probe1) (10) | softmax(probe2) (10) | softmax(final) (10)]. RAW, unchanged."""
    feats = np.concatenate(
        [_softmax(cache.probe1_logits), _softmax(cache.probe2_logits), _softmax(cache.final_logits)], axis=1
    )
    assert feats.shape[1] == PROB_DIM, f"Expected {PROB_DIM}-dim probability features, got {feats.shape[1]}"
    return feats.astype(np.float32)


def build_disagreement_features(cache) -> np.ndarray:
    """(N, 6) = [L1(p1,p2), L1(p1,f), L1(p2,f), agree(p1,p2), agree(p1,f), agree(p2,f)]. RAW, unchanged."""
    p1 = _softmax(cache.probe1_logits)
    p2 = _softmax(cache.probe2_logits)
    pf = _softmax(cache.final_logits)

    l1_12 = np.sum(np.abs(p1 - p2), axis=1)
    l1_1f = np.sum(np.abs(p1 - pf), axis=1)
    l1_2f = np.sum(np.abs(p2 - pf), axis=1)

    pred1 = np.argmax(cache.probe1_logits, axis=1)
    pred2 = np.argmax(cache.probe2_logits, axis=1)
    predf = np.argmax(cache.final_logits, axis=1)
    agree_12 = (pred1 == pred2).astype(np.float32)
    agree_1f = (pred1 == predf).astype(np.float32)
    agree_2f = (pred2 == predf).astype(np.float32)

    feats = np.stack([l1_12, l1_1f, l1_2f, agree_12, agree_1f, agree_2f], axis=1)
    assert feats.shape[1] == DISAGREE_DIM, f"Expected {DISAGREE_DIM}-dim disagreement features, got {feats.shape[1]}"
    return feats.astype(np.float32)


@dataclass
class StandardizationStats:
    mean: np.ndarray  # (112,)
    std: np.ndarray   # (112,), floor-guarded against zero-variance dims


def fit_standardization(train_repr_features: np.ndarray) -> StandardizationStats:
    """Fit mean/std EXCLUSIVELY on the given (training) representation features."""
    mean = train_repr_features.mean(axis=0)
    std = train_repr_features.std(axis=0)
    std = np.where(std > 1e-8, std, 1.0)  # guard against a degenerate zero-variance dimension
    return StandardizationStats(mean=mean.astype(np.float32), std=std.astype(np.float32))


def apply_standardization(repr_features: np.ndarray, stats: StandardizationStats) -> np.ndarray:
    return ((repr_features - stats.mean) / stats.std).astype(np.float32)


def build_all_features(cache, standardization: StandardizationStats) -> np.ndarray:
    """(N, 148) = [standardized representation (112) | raw probability (30) | raw disagreement (6)]."""
    repr_feats = apply_standardization(build_representation_features(cache), standardization)
    prob_feats = build_probability_features(cache)
    disagree_feats = build_disagreement_features(cache)
    feats = np.concatenate([repr_feats, prob_feats, disagree_feats], axis=1)
    assert feats.shape[1] == TOTAL_DIM, f"Expected {TOTAL_DIM}-dim total features, got {feats.shape[1]}"
    assert np.all(np.isfinite(feats)), "Non-finite values in FailSense input features"
    return feats


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class FailSenseV1(nn.Module):
    def __init__(self):
        super().__init__()
        self.repr_branch = nn.Linear(REPR_DIM, 32)
        self.prob_branch = nn.Linear(PROB_DIM, 16)
        self.disagree_branch = nn.Linear(DISAGREE_DIM, 8)
        self.fusion = nn.Linear(32 + 16 + 8, 32)
        self.output = nn.Linear(32, 1)

    def forward(self, repr_feat: torch.Tensor, prob_feat: torch.Tensor, disagree_feat: torch.Tensor) -> torch.Tensor:
        r = F.relu(self.repr_branch(repr_feat))
        p = F.relu(self.prob_branch(prob_feat))
        d = F.relu(self.disagree_branch(disagree_feat))
        fused = F.relu(self.fusion(torch.cat([r, p, d], dim=1)))
        return self.output(fused).squeeze(-1)  # raw logit

    def failure_probability(self, repr_feat: torch.Tensor, prob_feat: torch.Tensor, disagree_feat: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(repr_feat, prob_feat, disagree_feat))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def failsense_failure_score(failure_probability: np.ndarray) -> np.ndarray:
    """sigmoid(raw_output) IS already the failure score (higher = more likely to fail)."""
    return failure_probability


def failsense_confidence(failure_probability: np.ndarray) -> np.ndarray:
    """1 - P(failure) (higher = more confident), for AURC/risk-coverage."""
    return 1.0 - failure_probability


def split_features(features: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice a (N,148) feature matrix back into its three branch inputs, using the FIXED, documented order."""
    repr_feat = features[:, :REPR_DIM]
    prob_feat = features[:, REPR_DIM : REPR_DIM + PROB_DIM]
    disagree_feat = features[:, REPR_DIM + PROB_DIM :]
    return repr_feat, prob_feat, disagree_feat


# --------------------------------------------------------------------------
# Checkpointing (includes standardization stats, per instructions)
# --------------------------------------------------------------------------
def save_checkpoint(model: FailSenseV1, standardization: StandardizationStats, extra: dict) -> Path:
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


def load_checkpoint(device: torch.device) -> Tuple[FailSenseV1, StandardizationStats]:
    """Reload the saved FailSense checkpoint AND its standardization stats, FROZEN."""
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    model = FailSenseV1().to(device)
    model.load_state_dict(ckpt["state_dict"])
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    stats = StandardizationStats(mean=ckpt["standardization_mean"], std=ckpt["standardization_std"])
    return model, stats


# --------------------------------------------------------------------------
# Training (early stopping on CORRUPTED-VALIDATION AURC, not loss)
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
class FailSenseTrainingResult:
    num_parameters: int
    epochs: List[EpochMetrics]
    max_epochs: int
    patience: int
    best_epoch: int
    best_val_aurc_corrupted: float
    early_stopped: bool
    train_wall_time_seconds: float
    checkpoint_path: str


def train_failsense(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    val_features: np.ndarray,
    val_targets: np.ndarray,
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
    CORRUPTED-validation AURC (via failsense.metrics.aurc, the already
    reviewed/verified implementation) -- NOT on BCE loss, per instructions.
    """
    from . import metrics as metrics_module  # local import to avoid a module-level cycle with scripts

    torch.manual_seed(seed)
    model = FailSenseV1().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()  # unweighted

    # Split into the three branch inputs ONCE, then move each straight to
    # device -- avoids any GPU<->CPU round-tripping inside the per-batch loop.
    r_train_np, p_train_np, d_train_np = split_features(train_features)
    R_train = torch.from_numpy(r_train_np).float().to(device)
    P_train = torch.from_numpy(p_train_np).float().to(device)
    D_train = torch.from_numpy(d_train_np).float().to(device)
    y_train = torch.from_numpy(train_targets).float().to(device)

    r_val_np, p_val_np, d_val_np = split_features(val_features)
    R_val = torch.from_numpy(r_val_np).float().to(device)
    P_val = torch.from_numpy(p_val_np).float().to(device)
    D_val = torch.from_numpy(d_val_np).float().to(device)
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
            r_b, p_b, d_b, yb = R_train[idx], P_train[idx], D_train[idx], y_train[idx]

            optimizer.zero_grad()
            logits = model(r_b, p_b, d_b)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * yb.shape[0]
        train_bce = total_loss / n

        # ---- Validation: full forward pass, then slice by clean/corrupted ----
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
    return model, result
