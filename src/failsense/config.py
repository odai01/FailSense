"""Central configuration for Model A: paths, pinned sources, and preprocessing.

All paths resolve relative to the FailSense project root and stay inside it,
per the project's isolation rules. Caches/weights/datasets/logs are kept
under ``.runtime/`` (already excluded from Git by ``.gitignore``); source
code and small generated reports live at the project root so they can be
tracked normally.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Paths (all inside FailSense/)
# --------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
RUNTIME_DIR: Path = PROJECT_ROOT / ".runtime"

# The session environment already exports TORCH_HOME=FailSense/.runtime/torch
# (set outside this repo, as part of the provisioned environment) -- we
# respect that existing convention rather than impose a second, unused
# cache location. If TORCH_HOME is ever unset, fall back to an in-project
# default so torch.hub still never writes outside FailSense/.
TORCH_HOME: Path = Path(os.environ.get("TORCH_HOME", str(RUNTIME_DIR / "cache" / "torch")))
DATA_DIR: Path = RUNTIME_DIR / "data"                   # CIFAR-10 dataset root
CIFAR10C_ROOT: Path = RUNTIME_DIR / "data" / "cifar10-c"  # holds the downloaded CIFAR-10-C.tar
CIFAR10C_DIR: Path = CIFAR10C_ROOT / "CIFAR-10-C"         # extracted *.npy files live here
LOG_DIR: Path = RUNTIME_DIR / "logs"                    # SLURM / script logs
REPORTS_DIR: Path = PROJECT_ROOT / "reports"            # small, tracked JSON/markdown reports

for _p in (TORCH_HOME, DATA_DIR, CIFAR10C_ROOT, LOG_DIR, REPORTS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# Make the resolved value explicit/canonical for any subprocesses.
os.environ["TORCH_HOME"] = str(TORCH_HOME)

# --------------------------------------------------------------------------
# Model A source: chenyaofo/pytorch-cifar-models, pinned to an exact commit
# --------------------------------------------------------------------------
# Pinned on 2026-12-07 by resolving the `master` branch HEAD via the GitHub
# API (`GET /repos/chenyaofo/pytorch-cifar-models/commits/master`). Using a
# full commit SHA (rather than a branch/tag) ensures the exact model code
# and weight URL referenced here can never silently change upstream.
HUB_REPO: str = "chenyaofo/pytorch-cifar-models"
HUB_REVISION: str = "786c16252c0fc58ee9adac063f8337cc4a7a497a"
HUB_SPEC: str = f"{HUB_REPO}:{HUB_REVISION}"

MODEL_ENTRYPOINT: str = "cifar10_resnet20"
NUM_CLASSES: int = 10
INPUT_SIZE: int = 32  # CIFAR images are 32x32

# Reported by the pinned commit's README.md Model Zoo table for `resnet20`
# under CIFAR-10 (used below only as a sanity target, not a hard assertion,
# since exact reproduction depends on the original eval framework/precision).
REPORTED_TOP1_ACCURACY: float = 92.60  # percent, on the standard CIFAR-10 test split
REPORTED_PARAMS_M: float = 0.27        # millions of parameters, per README

# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------
# chenyaofo/pytorch-cifar-models ships ONLY model definitions and released
# weights -- no training script, dataset/transform code, or config file is
# present at the pinned commit itself (verified by listing the repo tree and
# reading resnet.py / README.md directly; neither defines a mean/std).
#
# VERIFIED SOURCE (authoritative): the repo's own published training log for
# this exact checkpoint,
#   https://cdn.jsdelivr.net/gh/chenyaofo/pytorch-cifar-models@logs/logs/cifar10/resnet20/default.log
# which dumps its full run config at the top of the log, including:
#   data.mean = [0.4914, 0.4822, 0.4465]
#   data.std  = [0.2023, 0.1994, 0.2010]
# and whose final line reports "best val top1-acc=92.60%" (epoch 183) --
# exactly matching REPORTED_TOP1_ACCURACY above and the model.pretrained=False
# / model.name=cifar10_resnet20 entry in that same config dump, confirming
# this log corresponds to the released cifar10_resnet20 checkpoint.
#
# PREVIOUS ASSUMPTION (superseded, kept here only for the record): before
# this log was located, CIFAR10_STD was set to (0.2471, 0.2435, 0.2616) --
# the de-facto "generic CIFAR-10" std popularized by several other (unrelated)
# CIFAR training repos, used as a placeholder pending verification. It was
# empirically close (measured 92.11% vs. reported 92.60%, 0.49pp off) but is
# NOT what this checkpoint was actually trained/evaluated with, and has been
# replaced below. CIFAR10_MEAN was already correct under both versions.
CIFAR10_MEAN: tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
CIFAR10_STD: tuple[float, float, float] = (0.2023, 0.1994, 0.2010)

# --------------------------------------------------------------------------
# Intermediate layers exposed for later (Model B) use
# --------------------------------------------------------------------------
# Names refer to the pinned CifarResNet's named children (see model.py).
# Chosen to give one checkpoint per architectural stage, from stem to
# penultimate features, matching the 4 natural "depths" of a CIFAR
# ResNet-20: stem -> layer1 (16ch) -> layer2 (32ch) -> layer3 (64ch) -> pooled features.
INTERMEDIATE_LAYERS: tuple[str, ...] = ("conv1", "layer1", "layer2", "layer3", "avgpool")

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
DEFAULT_SEED: int = 0
