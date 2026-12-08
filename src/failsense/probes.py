"""Lightweight LINEAR classification probes on frozen, cached Model A features.

Each probe is a single ``nn.Linear(in_features, num_classes)`` -- no hidden
layers, no nonlinearity -- trained with plain cross-entropy on GAP'd
features from one intermediate layer. This is the standard "linear probe"
protocol for measuring how linearly separable a representation is at a
given depth; it is intentionally much simpler than ConfidNet's 5-dense-layer
confidence head (that remains a distinct, later component).

Training operates on small, already-extracted feature tensors (16- or
32-dim vectors), so it never touches Model A or the image pipeline again.

Early stopping: validation loss is evaluated every epoch; the
best-so-far state dict is kept in memory and written to disk once training
ends (max_epochs reached, or `patience` epochs pass with no improvement).
The returned module always has the BEST checkpoint's weights loaded, not
necessarily the last epoch's.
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

CHECKPOINT_DIR: Path = config.RUNTIME_DIR / "checkpoints"


class LinearProbe(nn.Module):
    """A single linear layer: pooled features (C,) -> class logits (num_classes,)."""

    def __init__(self, in_features: int, num_classes: int = config.NUM_CLASSES):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


@dataclass
class EpochMetrics:
    epoch: int
    train_loss: float
    train_accuracy: float
    val_loss: float
    val_accuracy: float
    is_best: bool  # True iff this epoch set a new best (lowest) val_loss


@dataclass
class ProbeTrainingResult:
    layer_name: str
    in_features: int
    num_parameters: int
    epochs: List[EpochMetrics]       # one entry per epoch actually run (<= max_epochs)
    max_epochs: int
    patience: int
    best_epoch: int                  # 1-indexed epoch that produced the saved checkpoint
    best_val_loss: float
    best_val_accuracy: float
    early_stopped: bool               # True if stopped before max_epochs due to patience
    train_wall_time_seconds: float
    checkpoint_path: str

    # kept for compatibility with earlier reporting code that read these directly
    @property
    def val_accuracy(self) -> float:
        return self.best_val_accuracy

    @property
    def val_loss(self) -> float:
        return self.best_val_loss


def checkpoint_path_for(layer_name: str) -> Path:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    return CHECKPOINT_DIR / f"probe_{layer_name}_best.pt"


def save_checkpoint(probe: LinearProbe, layer_name: str, result: ProbeTrainingResult) -> Path:
    path = checkpoint_path_for(layer_name)
    torch.save(
        {
            "layer_name": layer_name,
            "in_features": probe.in_features,
            "num_classes": probe.num_classes,
            "state_dict": probe.state_dict(),
            "best_epoch": result.best_epoch,
            "best_val_loss": result.best_val_loss,
            "best_val_accuracy": result.best_val_accuracy,
        },
        path,
    )
    return path


def load_checkpoint(layer_name: str, device: torch.device) -> LinearProbe:
    """Reload a saved probe exactly as trained (architecture + weights), FROZEN."""
    path = checkpoint_path_for(layer_name)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    probe = LinearProbe(ckpt["in_features"], ckpt["num_classes"]).to(device)
    probe.load_state_dict(ckpt["state_dict"])
    for p in probe.parameters():
        p.requires_grad = False
    probe.eval()
    return probe


def train_probe(
    layer_name: str,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    device: torch.device,
    max_epochs: int = 100,
    patience: int = 10,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    seed: int = 42,
) -> Tuple[LinearProbe, ProbeTrainingResult]:
    """Train one linear probe on cached features with early stopping on val loss.

    Evaluates validation loss every epoch. Keeps an in-memory copy of the
    best-so-far state dict (lowest val loss); stops once `patience` epochs
    pass without a new best, or at `max_epochs`, whichever comes first.
    The returned module has the BEST epoch's weights loaded, and that
    checkpoint is also written to disk (see `save_checkpoint`).

    Optimizer: Adam, lr=1e-3, no weight decay -- unchanged, untuned default
    from the original 30-epoch run (architecture and optimizer family are
    held fixed; only the stopping rule changes).
    """
    torch.manual_seed(seed)
    in_features = train_features.shape[1]
    probe = LinearProbe(in_features).to(device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=lr, weight_decay=weight_decay)

    X_train = torch.from_numpy(train_features).float().to(device)
    y_train = torch.from_numpy(train_labels).long().to(device)
    X_val = torch.from_numpy(val_features).float().to(device)
    y_val = torch.from_numpy(val_labels).long().to(device)

    n = X_train.shape[0]
    epochs_metrics: List[EpochMetrics] = []

    best_val_loss = float("inf")
    best_val_acc = float("nan")
    best_epoch = 0
    best_state = None
    epochs_since_best = 0
    early_stopped = False

    start = time.time()
    for epoch in range(1, max_epochs + 1):
        probe.train()
        perm = torch.randperm(n, device=device)
        total_loss = 0.0
        total_correct = 0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = X_train[idx], y_train[idx]
            optimizer.zero_grad()
            logits = probe(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.shape[0]
            total_correct += (logits.argmax(1) == yb).sum().item()
        train_loss = total_loss / n
        train_acc = 100.0 * total_correct / n

        probe.eval()
        with torch.no_grad():
            val_logits = probe(X_val)
            val_loss = F.cross_entropy(val_logits, y_val).item()
            val_acc = 100.0 * (val_logits.argmax(1) == y_val).float().mean().item()

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(probe.state_dict())
            epochs_since_best = 0
        else:
            epochs_since_best += 1

        epochs_metrics.append(
            EpochMetrics(
                epoch=epoch,
                train_loss=train_loss,
                train_accuracy=train_acc,
                val_loss=val_loss,
                val_accuracy=val_acc,
                is_best=is_best,
            )
        )

        if epochs_since_best >= patience:
            early_stopped = True
            break
    elapsed = time.time() - start

    assert best_state is not None
    probe.load_state_dict(best_state)
    probe.eval()

    result = ProbeTrainingResult(
        layer_name=layer_name,
        in_features=in_features,
        num_parameters=probe.num_parameters(),
        epochs=epochs_metrics,
        max_epochs=max_epochs,
        patience=patience,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        best_val_accuracy=best_val_acc,
        early_stopped=early_stopped,
        train_wall_time_seconds=elapsed,
        checkpoint_path="",  # filled in by the caller after save_checkpoint()
    )
    return probe, result
