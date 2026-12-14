"""FailSense ablation architectures: isolates the marginal contribution of
intermediate representations and explicit cross-layer disagreement to
FailSense V1's 148-dim fused design.

Three new configurations, sharing V1's exact per-branch architecture and
overall depth (branch(es) -> concat -> fusion(32)+ReLU -> output(1)),
differing ONLY in which feature groups (and therefore which branches) are
present:

  repr_only      (64-dim):  final-layer (layer3) representation only.
  repr_prob      (142-dim): representation (112, layer1+2+3) + probability (30), no disagreement.
  prob_disagree  (36-dim):  probability (30) + disagreement (6), no raw representation.

The 4th configuration ("full V1", 148-dim) is NOT reimplemented here -- it
is FailSenseV1 itself (failsense_v1.py), reused UNCHANGED as the existing,
already-verified reference point; this module never trains or modifies it.

Feature construction reuses failsense_v1's UNCHANGED feature builders
(build_representation_features, build_probability_features,
build_disagreement_features) -- each ablation config simply selects a
subset of their outputs. Representation features (when present) are
standardized with train-only mean/std, same convention as V1;
probability/disagreement features stay raw, same convention as V1.

KNOWN, ACCEPTED LIMITATION (documented, not hidden): because each present
branch is kept architecturally IDENTICAL to V1's corresponding branch
(not shrunk/grown to equalize total capacity), the 4 configurations have
substantially different trainable parameter counts (1,385 - 6,025, a
4.3x range: repr_only=3,169, repr_prob=5,713, prob_disagree=1,385,
full_v1=6,025). Any performance difference between the smallest and
largest configurations reflects BOTH feature content and capacity -- an
inherent property of a feature-ablation design that holds per-branch
architecture fixed, not a flaw to be "fixed" by padding smaller configs
with extra, unmotivated parameters (which would introduce a different
confound). All interpretation of these results must account for this
explicitly, per review instructions.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config
from .failsense_v1 import (
    DISAGREE_DIM,
    PROB_DIM,
    StandardizationStats,
    apply_standardization,
    build_disagreement_features,
    build_probability_features,
    build_representation_features,
    fit_standardization,
)

ReprMode = Optional[Literal["final_layer_only", "all_layers"]]

ABLATION_CONFIGS = {
    "repr_only":     {"repr_mode": "final_layer_only", "use_prob": False, "use_disagree": False},
    "repr_prob":     {"repr_mode": "all_layers",        "use_prob": True,  "use_disagree": False},
    "prob_disagree": {"repr_mode": None,                 "use_prob": True,  "use_disagree": True},
}
ABLATION_CONFIG_NAMES = tuple(ABLATION_CONFIGS.keys())

REPR_DIM_BY_MODE = {"final_layer_only": 64, "all_layers": 112, None: 0}

EXPECTED_TRAINABLE_PARAMS = {"repr_only": 3169, "repr_prob": 5713, "prob_disagree": 1385}


def checkpoint_path(config_name: str) -> Path:
    assert config_name in ABLATION_CONFIGS, f"Unknown ablation config: {config_name!r}"
    return config.RUNTIME_DIR / "checkpoints" / f"failsense_ablation_{config_name}_best.pt"


# --------------------------------------------------------------------------
# Feature construction (pure numpy; reuses failsense_v1's unchanged builders)
# --------------------------------------------------------------------------
def fit_ablation_standardization(train_cache, config_name: str) -> Optional[StandardizationStats]:
    """Fit mean/std EXCLUSIVELY on training representation features, restricted
    to whatever subset (layer3-only, or layer1+2+3) this config uses. Returns
    None for configs with no representation branch (prob_disagree).
    """
    spec = ABLATION_CONFIGS[config_name]
    if spec["repr_mode"] is None:
        return None
    full_repr = build_representation_features(train_cache)  # (N, 112): [layer1(16)|layer2(32)|layer3(64)]
    raw = full_repr[:, 48:] if spec["repr_mode"] == "final_layer_only" else full_repr
    return fit_standardization(raw)


def build_ablation_features(cache, config_name: str, repr_stats: Optional[StandardizationStats]) -> np.ndarray:
    """(N, d) feature matrix for this ablation config, in the FIXED order
    [standardized representation? | raw probability? | raw disagreement?] --
    matching the slicing order FailSenseAblation.forward expects.
    """
    spec = ABLATION_CONFIGS[config_name]
    parts = []
    if spec["repr_mode"] is not None:
        full_repr = build_representation_features(cache)
        raw = full_repr[:, 48:] if spec["repr_mode"] == "final_layer_only" else full_repr
        assert repr_stats is not None, f"{config_name} requires representation standardization stats"
        parts.append(apply_standardization(raw, repr_stats))
    if spec["use_prob"]:
        parts.append(build_probability_features(cache))
    if spec["use_disagree"]:
        parts.append(build_disagreement_features(cache))
    assert parts, f"Ablation config {config_name!r} has no active feature groups"
    feats = np.concatenate(parts, axis=1)
    assert np.all(np.isfinite(feats)), f"Non-finite values in {config_name} input features"
    return feats.astype(np.float32)


# --------------------------------------------------------------------------
# Model: one generic class realizing all 3 ablation configs
# --------------------------------------------------------------------------
class FailSenseAblation(nn.Module):
    """branch(es) present -> concat -> fusion(32)+ReLU -> output(1). Each
    present branch is architecturally IDENTICAL to its FailSense V1
    counterpart (same Linear shape); only which branches exist, and the
    fusion layer's input width, differ by config.
    """

    def __init__(self, config_name: str):
        super().__init__()
        assert config_name in ABLATION_CONFIGS, f"Unknown ablation config: {config_name!r}"
        spec = ABLATION_CONFIGS[config_name]
        self.config_name = config_name
        self.repr_mode = spec["repr_mode"]
        self.use_prob = spec["use_prob"]
        self.use_disagree = spec["use_disagree"]

        concat_dim = 0
        self.repr_branch = None
        self.prob_branch = None
        self.disagree_branch = None

        if self.repr_mode is not None:
            d_repr = REPR_DIM_BY_MODE[self.repr_mode]
            self.repr_branch = nn.Linear(d_repr, 32)
            concat_dim += 32
        if self.use_prob:
            self.prob_branch = nn.Linear(PROB_DIM, 16)
            concat_dim += 16
        if self.use_disagree:
            self.disagree_branch = nn.Linear(DISAGREE_DIM, 8)
            concat_dim += 8

        assert concat_dim > 0
        self.fusion = nn.Linear(concat_dim, 32)
        self.output = nn.Linear(32, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """`features` is this config's full input tensor, already built in the
        FIXED order [repr? | prob? | disagree?] by build_ablation_features --
        re-sliced here into its constituent branch inputs.
        """
        idx = 0
        parts = []
        if self.repr_branch is not None:
            d = self.repr_branch.in_features
            parts.append(F.relu(self.repr_branch(features[:, idx:idx + d])))
            idx += d
        if self.prob_branch is not None:
            d = self.prob_branch.in_features
            parts.append(F.relu(self.prob_branch(features[:, idx:idx + d])))
            idx += d
        if self.disagree_branch is not None:
            d = self.disagree_branch.in_features
            parts.append(F.relu(self.disagree_branch(features[:, idx:idx + d])))
            idx += d
        assert idx == features.shape[1], f"Feature width mismatch: consumed {idx}, got {features.shape[1]}"
        fused = F.relu(self.fusion(torch.cat(parts, dim=1)))
        return self.output(fused).squeeze(-1)

    def failure_probability(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(features))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def failure_score(failure_probability: np.ndarray) -> np.ndarray:
    return failure_probability


def confidence(failure_probability: np.ndarray) -> np.ndarray:
    return 1.0 - failure_probability


# --------------------------------------------------------------------------
# Checkpointing
# --------------------------------------------------------------------------
def save_checkpoint(model: FailSenseAblation, repr_stats: Optional[StandardizationStats], extra: dict) -> Path:
    path = checkpoint_path(model.config_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config_name": model.config_name,
            "standardization_mean": repr_stats.mean if repr_stats is not None else None,
            "standardization_std": repr_stats.std if repr_stats is not None else None,
            **extra,
        },
        path,
    )
    return path


def load_checkpoint(config_name: str, device: torch.device) -> Tuple[FailSenseAblation, Optional[StandardizationStats]]:
    path = checkpoint_path(config_name)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    assert ckpt["config_name"] == config_name
    model = FailSenseAblation(config_name).to(device)
    model.load_state_dict(ckpt["state_dict"])
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    stats = None
    if ckpt["standardization_mean"] is not None:
        stats = StandardizationStats(mean=ckpt["standardization_mean"], std=ckpt["standardization_std"])
    return model, stats


# --------------------------------------------------------------------------
# Training -- IDENTICAL hyperparameters, loss, optimizer and
# checkpoint-selection criterion to FailSense V1 (lowest corrupted-
# validation AURC), for fair comparability. Only the model's forward pass
# (single feature tensor, variable width) differs from V1's 3-tensor call.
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
    is_best: bool


@dataclass
class AblationTrainingResult:
    config_name: str
    num_parameters: int
    epochs: List[EpochMetrics]
    max_epochs: int
    patience: int
    best_epoch: int
    best_val_aurc_corrupted: float
    early_stopped: bool
    train_wall_time_seconds: float
    checkpoint_path: str


def train_ablation(
    config_name: str,
    train_features: np.ndarray,
    train_targets: np.ndarray,
    val_features: np.ndarray,
    val_targets: np.ndarray,
    val_is_corrupted: np.ndarray,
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
    model = FailSenseAblation(config_name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    X_train = torch.from_numpy(train_features).float().to(device)
    y_train = torch.from_numpy(train_targets).float().to(device)
    X_val = torch.from_numpy(val_features).float().to(device)
    y_val_np = val_targets

    val_clean_mask = ~val_is_corrupted
    val_corrupted_mask = val_is_corrupted

    n = X_train.shape[0]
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
            x_b, y_b = X_train[idx], y_train[idx]
            optimizer.zero_grad()
            logits = model(x_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * y_b.shape[0]
        train_bce = total_loss / n

        model.eval()
        with torch.no_grad():
            logits_val = model(X_val)
            failure_prob_val = torch.sigmoid(logits_val).cpu().numpy()

        def subset_metrics(mask):
            probs = failure_prob_val[mask]
            targets = y_val_np[mask]
            bce = float(-np.mean(targets * np.log(probs + 1e-12) + (1 - targets) * np.log(1 - probs + 1e-12)))
            fscore = failure_score(probs)
            conf = confidence(probs)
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

    result = AblationTrainingResult(
        config_name=config_name,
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
