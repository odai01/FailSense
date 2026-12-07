#!/usr/bin/env python
"""One-off asset staging: run on a node WITH internet access (the login node),
never as part of the SLURM job itself.

Downloads, into FailSense/.runtime/ only:
  1. The pinned torch.hub repo + pretrained Model A checkpoint
     (chenyaofo/pytorch-cifar-models @ commit 786c16252c0fc58ee9adac063f8337cc4a7a497a).
  2. The official CIFAR-10 dataset (train + test splits).

After this script succeeds once, scripts/sanity_check.py can run fully
offline (e.g. on a compute node without internet access), reading only
from the local .runtime cache.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401  (adds src/ to sys.path)

import torch
import torchvision

from failsense import config


def main() -> None:
    print(f"[download_assets] TORCH_HOME = {config.TORCH_HOME}")
    print(f"[download_assets] DATA_DIR   = {config.DATA_DIR}")
    print(f"[download_assets] Pinned hub spec: {config.HUB_SPEC}")

    print("\n[download_assets] Fetching hub repo + pretrained checkpoint ...")
    model = torch.hub.load(
        config.HUB_SPEC,
        config.MODEL_ENTRYPOINT,
        pretrained=True,
        trust_repo=True,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[download_assets] Loaded '{config.MODEL_ENTRYPOINT}' with {n_params:,} parameters.")

    print("\n[download_assets] Fetching CIFAR-10 (train split) ...")
    torchvision.datasets.CIFAR10(root=str(config.DATA_DIR), train=True, download=True)
    print("[download_assets] Fetching CIFAR-10 (test split) ...")
    torchvision.datasets.CIFAR10(root=str(config.DATA_DIR), train=False, download=True)

    print("\n[download_assets] Done. All assets cached under FailSense/.runtime/.")


if __name__ == "__main__":
    main()
