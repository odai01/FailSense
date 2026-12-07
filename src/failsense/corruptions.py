"""CIFAR-10-C corruption-type bookkeeping and the detector train/val/test split rule.

CIFAR-10-C (Hendrycks & Dietterich, ICLR 2019) ships 19 corruption types in
one release: the 15 "standard" types used throughout the robustness
literature, plus 4 "extra" types the authors added specifically so
researchers validating/tuning a method would not have to touch the same
corruption types used for final evaluation (see their paper, Appendix B,
and the released `CIFAR-10-C/` file listing).

FailSense's experimental design (per the agreed research plan) uses this
exact distinction:
  - The 15 STANDARD corruptions are reserved ENTIRELY for final testing and
    must not be touched by detector training or validation.
  - Of the 4 EXTRA corruptions, 3 are used for detector-training-time
    corruption exposure and 1 is held out for detector validation.

Actual filenames are verified against the downloaded archive in
``scripts/build_splits.py`` (see ``verify_against_archive`` below) rather
than assumed from memory alone.
"""
from __future__ import annotations

from typing import Tuple

# The 15 corruption types evaluated in the original ImageNet-C/CIFAR-10-C
# benchmark table (Hendrycks & Dietterich, 2019, Figure 1 / Table 1).
STANDARD_CORRUPTIONS: Tuple[str, ...] = (
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
)

# The 4 additional corruption types the authors released specifically for
# validation/model-selection purposes, kept disjoint from STANDARD_CORRUPTIONS.
EXTRA_CORRUPTIONS: Tuple[str, ...] = (
    "speckle_noise",
    "gaussian_blur",
    "spatter",
    "saturate",
)

# --------------------------------------------------------------------------
# Detector-side train/validation assignment of the 4 EXTRA corruptions.
# --------------------------------------------------------------------------
# The instruction was "use three ... for detector training and the fourth
# for validation" without naming which one. Absent a stated preference, we
# pick deterministically and transparently: EXTRA_CORRUPTIONS sorted
# alphabetically, first 3 -> training exposure, last 1 -> validation
# exposure. This is an arbitrary-but-documented tie-break, not a research
# decision -- swap EXTRA_VAL_CORRUPTION for a different one of the 4 at any
# time; nothing downstream depends on which specific one is chosen.
_sorted_extra = tuple(sorted(EXTRA_CORRUPTIONS))
EXTRA_TRAIN_CORRUPTIONS: Tuple[str, ...] = _sorted_extra[:3]
EXTRA_VAL_CORRUPTION: str = _sorted_extra[3]

SEVERITIES: Tuple[int, ...] = (1, 2, 3, 4, 5)

ALL_CORRUPTIONS: Tuple[str, ...] = STANDARD_CORRUPTIONS + EXTRA_CORRUPTIONS


def verify_against_archive(available_names: set[str]) -> None:
    """Raise if the actual archive's corruption names don't match our assumed lists.

    ``available_names`` should be the set of corruption-type names actually
    found in the downloaded CIFAR-10-C archive (filenames minus ``.npy``,
    excluding ``labels``). Called from scripts/build_splits.py right after
    extraction so a mismatch is caught immediately rather than silently
    producing wrong splits.
    """
    missing = set(ALL_CORRUPTIONS) - available_names
    unexpected = available_names - set(ALL_CORRUPTIONS) - {"labels"}
    if missing:
        raise ValueError(f"Corruption types assumed in corruptions.py but missing from archive: {sorted(missing)}")
    if unexpected:
        raise ValueError(
            f"Archive contains corruption types not accounted for in corruptions.py: {sorted(unexpected)}"
        )
