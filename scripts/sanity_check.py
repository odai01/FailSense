#!/usr/bin/env python
"""Model A sanity check, optionally including preprocessing verification.

Checks performed (Model A only -- no Model B / probes / ensembles):
  1. Environment report: torch/torchvision versions, device, dtype.
  2. Architecture introspection: module tree, intermediate-layer output shapes.
  3. Small inference sanity test on CIFAR-10 TRAINING samples: shapes, dtype,
     no NaN/Inf, frozen-parameter invariants, determinism of repeated passes.
  4. OPTIONAL, via --with-test-eval (off by default): preprocessing
     verification on the full CIFAR-10 TEST set (10,000 images), measuring
     top-1 accuracy against the accuracy the pinned upstream repo reports.
     Left OFF by default so this script does not touch the test split
     before FailSense's experimental train/val/test (and corruption
     hold-out) splits are formally established -- run it explicitly only
     when that is an intended, one-off verification step.

Writes a JSON report to FailSense/reports/model_a_summary.json and exits
with a non-zero status if any hard invariant (or the accuracy check, when
requested) fails.
"""
from __future__ import annotations

import argparse
import datetime
import json
import platform
import sys

import _bootstrap  # noqa: F401

import torch
import torchvision

from failsense import config
from failsense.inspect_model import architecture_summary
from failsense.model import load_model_a
from failsense.sanity import run_training_batch_sanity, verify_preprocessing_on_test_set


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def environment_report(device: torch.device) -> dict:
    report = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
    }
    if torch.cuda.is_available():
        report["cuda_version"] = torch.version.cuda
        report["gpu_name"] = torch.cuda.get_device_name(device)
        report["gpu_capability"] = ".".join(str(x) for x in torch.cuda.get_device_capability(device))
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-test-eval",
        action="store_true",
        default=False,
        help=(
            "Also run the full CIFAR-10 TEST-set preprocessing-verification "
            "step. OFF by default -- enable only as a deliberate, one-off "
            "check, not before experimental splits are established."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(config.DEFAULT_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    report: dict = {"environment": environment_report(device)}
    print("=" * 70)
    print("FailSense -- Model A sanity check")
    print("=" * 70)
    print(json.dumps(report["environment"], indent=2))

    n_steps = 3 if args.with_test_eval else 2

    print("\n[1/{}] Loading Model A (frozen, FP32, pinned hub revision) ...".format(n_steps))
    model = load_model_a(device=device)

    arch = architecture_summary(model, device=device)
    report["architecture"] = arch
    print(json.dumps(arch, indent=2))

    hard_failures = []
    if arch["dtype"] != "torch.float32":
        hard_failures.append(f"Model A is not FP32 (found {arch['dtype']}).")
    if arch["num_trainable_parameters"] != 0:
        hard_failures.append(
            f"Model A has {arch['num_trainable_parameters']} trainable parameters; expected 0 (frozen)."
        )

    print(f"\n[2/{n_steps}] Running small inference sanity test on CIFAR-10 TRAINING samples ...")
    batch_result = run_training_batch_sanity(model, device=device, batch_size=32)
    report["training_batch_sanity"] = batch_result.__dict__
    print(json.dumps(batch_result.__dict__, indent=2))

    if batch_result.any_nan or batch_result.any_inf:
        hard_failures.append("NaN/Inf detected in Model A logits on the sanity batch.")
    if not batch_result.all_params_frozen:
        hard_failures.append("Some Model A parameters have requires_grad=True.")
    if not batch_result.model_in_eval_mode:
        hard_failures.append("Model A backbone is not in eval() mode.")
    if not batch_result.deterministic_repeat:
        hard_failures.append("Repeated forward passes on the same batch are not identical.")
    if tuple(batch_result.logits_shape) != (batch_result.batch_size, config.NUM_CLASSES):
        hard_failures.append(f"Unexpected logits shape: {batch_result.logits_shape}.")

    acc_result = None
    if args.with_test_eval:
        print(f"\n[3/{n_steps}] Verifying preprocessing via full CIFAR-10 TEST set top-1 accuracy ...")
        acc_result = verify_preprocessing_on_test_set(model, device=device)
        report["preprocessing_verification"] = acc_result.__dict__
        print(json.dumps(acc_result.__dict__, indent=2))
    else:
        print(
            "\n[skip] Test-set preprocessing verification NOT run (pass --with-test-eval "
            "to enable). Experimental splits are not yet established; the test set is "
            "intentionally left untouched by this run."
        )
        report["preprocessing_verification"] = None

    report["hard_failures"] = hard_failures
    report["all_hard_checks_passed"] = len(hard_failures) == 0
    report["preprocessing_verified"] = acc_result.passed if acc_result is not None else None
    checks_passed = len(hard_failures) == 0 and (acc_result is None or acc_result.passed)
    report["overall_status"] = "PASS" if checks_passed else "FAIL"

    out_path = config.REPORTS_DIR / "model_a_summary.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[sanity_check] Wrote report to {out_path}")
    print(f"[sanity_check] OVERALL STATUS: {report['overall_status']}")

    if hard_failures:
        print("[sanity_check] Hard failures:")
        for f in hard_failures:
            print(f"  - {f}")

    return 0 if report["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
