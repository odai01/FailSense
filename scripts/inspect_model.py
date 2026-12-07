#!/usr/bin/env python
"""Standalone CLI: print Model A's architecture, intermediate layers, and output dims.

Does not require a GPU (runs fine on CPU for a quick look), but will use
CUDA automatically if available. Safe to run on the login node once assets
are staged (see download_assets.py), or inside the SLURM sanity job.
"""
from __future__ import annotations

import json

import _bootstrap  # noqa: F401

import torch

from failsense import config
from failsense.inspect_model import architecture_summary, module_tree
from failsense.model import load_model_a


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[inspect_model] device = {device}")

    model = load_model_a(device=device)

    print("\n[inspect_model] ===== Module tree =====")
    print(module_tree(model))

    summary = architecture_summary(model, device=device)
    print("\n[inspect_model] ===== Architecture summary =====")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
