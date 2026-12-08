"""ConfidNet (Corbiere et al., NeurIPS 2019), adapted to Model A's 64-dim
penultimate representation.

Verified directly against the paper (arXiv:1910.04851) and the official
repository (github.com/valeoai/ConfidNet), specifically
``confidnet/models/vgg16_selfconfid_classic.py`` (and the SVHN/MNIST
variants, to confirm the hidden width is backbone-independent),
``confidnet/utils/losses.py::SelfConfidMSELoss``, and
``confidnet/confs/selfconfid-classif.yaml`` (the official CIFAR-10
self-confidence training config).

ARCHITECTURE (verified, unchanged from the original): 5 fully-connected
layers -- input -> 400 -> 400 -> 400 -> 400 -> 1 -- ReLU between hidden
layers, NO activation on the final layer (it outputs a raw logit; sigmoid
is applied externally, exactly as in the official loss/eval code, not
inside the model). The hidden width (400) is NOT rescaled for our much
smaller 64-dim input: the official repo uses the same fixed width of 400
for VGG16 (512-dim), the SVHN small convnet (configurable feature_dim),
and the MNIST small convnet (128-dim) alike -- so "the original five-
dense-layer confidence network" means literally these fixed dimensions,
not a width proportional to the input. FLAGGED CONSEQUENCE: this makes
our ConfidNet head itself have ~508K parameters, noticeably LARGER than
Model A's own 272K -- a direct, faithful-to-the-original-repo consequence
of porting a fixed-400-width head onto a much smaller backbone, not a
choice made here.

EXPLICIT DEVIATION FROM THE ORIGINAL PAPER (approved, documented): the
paper's Algorithm has an optional SECOND stage where a duplicated copy of
the backbone encoder is unfrozen and fine-tuned jointly with ConfidNet.
Per instructions, we do NOT do this -- Model A stays completely frozen,
and ConfidNet trains as a standalone head on cached 64-dim features. This
corresponds exactly to stage 1 only ("selfconfid_classic", not
"selfconfid_cloning" in the official repo's own naming), which is also
the primary, non-fine-tuned baseline ConfidNet variant most prominently
reported in the paper.

TCP TARGET (verified against SelfConfidMSELoss): TCP(x, y*) = softmax(Model
A's final logits)[y*], i.e. the softmax probability mass on the ground-
truth class. Confirmed NOT the same as MCP (which takes the max over all
classes, not the true one). Loss is plain (unweighted) MSE between
sigmoid(ConfidNet(features)) and TCP -- the official CIFAR-10 config
(``selfconfid-classif.yaml``) uses ``weighting: 1``, which is a no-op in
the SelfConfidMSELoss formula (weights *= 1), confirming the officially-
used CIFAR-10 setting IS plain, unweighted MSE.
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

CHECKPOINT_PATH: Path = config.RUNTIME_DIR / "checkpoints" / "confidnet_best.pt"
HIDDEN_WIDTH = 400  # fixed, backbone-independent -- see module docstring
NUM_HIDDEN_LAYERS = 4  # input->400, then 3x 400->400, i.e. 5 Linear layers total


class ConfidNet(nn.Module):
    """5 Linear layers: input_dim -> 400 -> 400 -> 400 -> 400 -> 1 (raw logit)."""

    def __init__(self, input_dim: int = 64, hidden_width: int = HIDDEN_WIDTH):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_width = hidden_width
        self.uncertainty1 = nn.Linear(input_dim, hidden_width)
        self.uncertainty2 = nn.Linear(hidden_width, hidden_width)
        self.uncertainty3 = nn.Linear(hidden_width, hidden_width)
        self.uncertainty4 = nn.Linear(hidden_width, hidden_width)
        self.uncertainty5 = nn.Linear(hidden_width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns the RAW logit (N, 1) squeezed to (N,). No sigmoid here --
        matches the official model's forward(); sigmoid is applied by
        ``predicted_tcp`` / the loss function, exactly as in the original
        repo's SelfConfidMSELoss.
        """
        out = F.relu(self.uncertainty1(x))
        out = F.relu(self.uncertainty2(out))
        out = F.relu(self.uncertainty3(out))
        out = F.relu(self.uncertainty4(out))
        out = self.uncertainty5(out)
        return out.squeeze(-1)

    def predicted_tcp(self, x: torch.Tensor) -> torch.Tensor:
        """sigmoid(forward(x)) -- the predicted confidence (TCP estimate) in [0, 1]."""
        return torch.sigmoid(self.forward(x))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def compute_tcp_targets(final_logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """TCP(x, y*) = softmax(final_logits)[y*] -- verified against the
    official SelfConfidMSELoss: ``(probs * one_hot(target)).sum(dim=1)``.
    """
    final_logits = final_logits - np.max(final_logits, axis=-1, keepdims=True)
    exp = np.exp(final_logits)
    probs = exp / np.sum(exp, axis=-1, keepdims=True)
    return probs[np.arange(len(labels)), labels].astype(np.float32)


def confidnet_failure_score(predicted_tcp: np.ndarray) -> np.ndarray:
    """1 - predicted TCP, per instructions: the failure score (higher = more likely to fail)."""
    return 1.0 - predicted_tcp


@dataclass
class EpochMetrics:
    epoch: int
    train_loss: float
    val_loss: float
    is_best: bool


@dataclass
class ConfidNetTrainingResult:
    input_dim: int
    hidden_width: int
    num_parameters: int
    epochs: List[EpochMetrics]
    max_epochs: int
    patience: int
    best_epoch: int
    best_val_loss: float
    early_stopped: bool
    train_wall_time_seconds: float
    checkpoint_path: str


def save_checkpoint(model: ConfidNet, result: ConfidNetTrainingResult) -> Path:
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "input_dim": model.input_dim,
            "hidden_width": model.hidden_width,
            "state_dict": model.state_dict(),
            "best_epoch": result.best_epoch,
            "best_val_loss": result.best_val_loss,
        },
        CHECKPOINT_PATH,
    )
    return CHECKPOINT_PATH


def load_checkpoint(device: torch.device) -> ConfidNet:
    """Reload the saved ConfidNet checkpoint, FROZEN (eval mode, no grad)."""
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    model = ConfidNet(ckpt["input_dim"], ckpt["hidden_width"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    return model


def train_confidnet(
    train_features: np.ndarray,
    train_tcp_targets: np.ndarray,
    val_features: np.ndarray,
    val_tcp_targets: np.ndarray,
    device: torch.device,
    max_epochs: int,
    patience: int,
    batch_size: int = 128,
    lr: float = 1e-4,
    seed: int = 42,
) -> Tuple[ConfidNet, ConfidNetTrainingResult]:
    """Train ConfidNet with early stopping on validation MSE loss (lowest
    wins), matching the probe-training pattern already established.
    Optimizer/lr/batch_size default to the official CIFAR-10 selfconfid
    config (Adam, lr=1e-4, batch_size=128); max_epochs/patience are NOT
    from the original paper (which used a fixed 500 epochs with no early
    stopping) -- they are predeclared explicitly by the calling script,
    per instructions, before this function is invoked.
    """
    torch.manual_seed(seed)
    input_dim = train_features.shape[1]
    model = ConfidNet(input_dim=input_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    X_train = torch.from_numpy(train_features).float().to(device)
    t_train = torch.from_numpy(train_tcp_targets).float().to(device)
    X_val = torch.from_numpy(val_features).float().to(device)
    t_val = torch.from_numpy(val_tcp_targets).float().to(device)

    n = X_train.shape[0]
    epochs_metrics: List[EpochMetrics] = []
    best_val_loss = float("inf")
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
            xb, tb = X_train[idx], t_train[idx]
            optimizer.zero_grad()
            confidence = torch.sigmoid(model(xb))
            loss = F.mse_loss(confidence, tb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.shape[0]
        train_loss = total_loss / n

        model.eval()
        with torch.no_grad():
            val_confidence = torch.sigmoid(model(X_val))
            val_loss = F.mse_loss(val_confidence, t_val).item()

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_since_best = 0
        else:
            epochs_since_best += 1

        epochs_metrics.append(EpochMetrics(epoch=epoch, train_loss=train_loss, val_loss=val_loss, is_best=is_best))

        if epochs_since_best >= patience:
            early_stopped = True
            break
    elapsed = time.time() - start

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    result = ConfidNetTrainingResult(
        input_dim=input_dim,
        hidden_width=model.hidden_width,
        num_parameters=model.num_parameters(),
        epochs=epochs_metrics,
        max_epochs=max_epochs,
        patience=patience,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        early_stopped=early_stopped,
        train_wall_time_seconds=elapsed,
        checkpoint_path="",
    )
    return model, result
