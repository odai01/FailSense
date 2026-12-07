#!/usr/bin/env python
"""One-off: download CIFAR-10-C.tar (Hendrycks & Dietterich, 2019) from Zenodo.

Run on a node WITH internet access (the login node), never as part of a
SLURM job. The archive (~2.9GB) contains all 19 corruption types in one
file -- the 15 "standard" corruptions plus the 4 "extra" corruptions
(speckle_noise, gaussian_blur, spatter, saturate) the authors released
specifically for validation/model-selection use (see corruptions.py).
We do not download CIFAR-10-P (perturbation sequences, ~18GB) -- it is not
part of the agreed dataset-preparation scope.

After downloading, run scripts/build_splits.py to extract and verify it.
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import _bootstrap  # noqa: F401

from failsense import config

CIFAR10C_URL = "https://zenodo.org/record/2535967/files/CIFAR-10-C.tar"
EXPECTED_SIZE_BYTES = 2_918_471_680  # per the Zenodo record's own file metadata


def main() -> int:
    dest = config.CIFAR10C_ROOT / "CIFAR-10-C.tar"
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and dest.stat().st_size == EXPECTED_SIZE_BYTES:
        print(f"[download_cifar10c] Already present and correctly sized at {dest}.")
        return 0

    print(f"[download_cifar10c] Downloading {CIFAR10C_URL} -> {dest} (~2.9GB, this can take a while) ...")

    def _progress(block_num: int, block_size: int, total_size: int) -> None:
        downloaded = block_num * block_size
        if block_num % 2000 == 0 or downloaded >= total_size:
            pct = min(100.0, 100.0 * downloaded / total_size) if total_size > 0 else 0.0
            print(f"  {downloaded/1e6:.0f}MB / {total_size/1e6:.0f}MB ({pct:.1f}%)")

    urllib.request.urlretrieve(CIFAR10C_URL, dest, reporthook=_progress)

    actual_size = dest.stat().st_size
    print(f"[download_cifar10c] Done. Downloaded {actual_size} bytes (expected {EXPECTED_SIZE_BYTES}).")
    if actual_size != EXPECTED_SIZE_BYTES:
        print("[download_cifar10c] WARNING: size mismatch -- re-download before trusting this file.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
