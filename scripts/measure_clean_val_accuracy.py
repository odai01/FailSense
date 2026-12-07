#!/usr/bin/env python
"""Measure Model A's top-1 accuracy on the CLEAN detector-VALIDATION subset only.

Deliberately restricted: loads the detector split saved by
scripts/build_splits.py and evaluates ONLY the validation image IDs,
on their clean (uncorrupted) CIFAR-10 test images. The detector-train and
detector-test IDs, and all CIFAR-10-C corrupted data, are untouched by this
script. No training, no final-test evaluation.

Intended to run via SLURM (GPU), though the workload is small (~2,000
images) and would also run fine on CPU.
"""
from __future__ import annotations

import datetime
import json
import sys

import _bootstrap  # noqa: F401

import torch

from failsense import config, splits
from failsense.data import get_cifar10_test_subset_loader
from failsense.model import load_model_a


@torch.no_grad()
def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[measure_clean_val_accuracy] device = {device}")

    split = splits.load_split()
    print(
        f"[measure_clean_val_accuracy] Loaded split (seed={split.seed}): "
        f"train={len(split.train_ids)}, val={len(split.val_ids)}, test={len(split.test_ids)}"
    )

    model = load_model_a(device=device)
    loader = get_cifar10_test_subset_loader(split.val_ids, batch_size=500, download=False)

    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device=device, dtype=torch.float32)
        labels = labels.to(device)
        logits, _ = model(images)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.shape[0]

    assert total == len(split.val_ids), f"Expected to evaluate exactly {len(split.val_ids)} images, got {total}"

    accuracy = 100.0 * correct / total
    report = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device": str(device),
        "normalization_used": {"mean": config.CIFAR10_MEAN, "std": config.CIFAR10_STD},
        "split_seed": split.seed,
        "num_validation_images": total,
        "num_correct": correct,
        "clean_validation_top1_accuracy_percent": accuracy,
        "note": (
            "Evaluated ONLY the detector-validation image IDs on CLEAN (uncorrupted) "
            "images. detector-train and detector-test IDs, and all CIFAR-10-C data, "
            "were not touched by this script."
        ),
    }

    out_path = config.REPORTS_DIR / "clean_val_accuracy.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"[measure_clean_val_accuracy] Wrote report to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
