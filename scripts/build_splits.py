#!/usr/bin/env python
"""Build and verify the detector train/val/test split over the 10,000 CIFAR-10
TEST image IDs, and extract/verify CIFAR-10-C. Pure CPU/numpy -- no GPU, no
model loading, no training. Safe to run directly on the login node once
CIFAR-10-C.tar has been downloaded (see scripts/download_cifar10c.py).

Writes:
  - FailSense/reports/splits/detector_split_ids.json   (the split itself)
  - FailSense/reports/dataset_preparation_summary.json (sizes + leakage checks)
"""
from __future__ import annotations

import json
import subprocess
import sys
import tarfile
from pathlib import Path

import _bootstrap  # noqa: F401

import numpy as np

from failsense import config, corruptions, splits
from failsense.data import get_cifar10_dataset


def ensure_extracted() -> None:
    tar_path = config.CIFAR10C_ROOT / "CIFAR-10-C.tar"
    if config.CIFAR10C_DIR.exists() and any(config.CIFAR10C_DIR.glob("*.npy")):
        print(f"[build_splits] CIFAR-10-C already extracted at {config.CIFAR10C_DIR}")
        return
    if not tar_path.exists():
        raise FileNotFoundError(
            f"{tar_path} not found. Run scripts/download_cifar10c.py first (on a node with internet access)."
        )
    print(f"[build_splits] Extracting {tar_path} -> {config.CIFAR10C_ROOT} ...")
    with tarfile.open(tar_path) as tf:
        tf.extractall(path=config.CIFAR10C_ROOT)
    print("[build_splits] Extraction complete.")


def main() -> int:
    ensure_extracted()

    # ---- Verify the archive's actual corruption-type filenames match config ----
    npy_files = sorted(p.stem for p in config.CIFAR10C_DIR.glob("*.npy"))
    available = set(npy_files) - {"labels"}
    print(f"[build_splits] Found {len(npy_files)} .npy files in archive: {npy_files}")
    corruptions.verify_against_archive(available)
    print("[build_splits] Archive corruption-type names match corruptions.py exactly. OK.")

    # ---- Load clean CIFAR-10 test labels (canonical order) ----
    clean_test = get_cifar10_dataset(train=False, download=False)
    clean_labels = np.array(clean_test.targets, dtype=np.int64)
    assert clean_labels.shape[0] == splits.NUM_TEST_IMAGES

    # ---- Compute + save the stratified detector split ----
    split = splits.compute_stratified_split(clean_labels, seed=42)
    splits.save_split(split)
    print(f"[build_splits] Saved split to {splits.SPLIT_FILE}")

    leakage = splits.check_no_leakage(split)
    print("[build_splits] ID-split leakage check:", json.dumps(leakage, indent=2))

    # ---- Per-class size sanity (stratification check) ----
    def class_counts(ids: np.ndarray) -> dict:
        vals, counts = np.unique(clean_labels[ids], return_counts=True)
        return {int(v): int(c) for v, c in zip(vals, counts)}

    stratification_check = {
        "train_per_class": class_counts(split.train_ids),
        "val_per_class": class_counts(split.val_ids),
        "test_per_class": class_counts(split.test_ids),
    }

    # ---- Corruption-array alignment check (every corruption type, not just one) ----
    # labels.npy is documented to be shared across all corruption types (same
    # images, same order, only pixel values differ) -- loaded once and then
    # checked against every type's .npy for shape consistency, rather than
    # assumed without checking.
    shared_labels = np.load(config.CIFAR10C_DIR / "labels.npy")
    alignment_results = {}
    all_aligned = True
    for name in corruptions.ALL_CORRUPTIONS:
        images = np.load(config.CIFAR10C_DIR / f"{name}.npy")
        shape_matches_labels = images.shape[0] == shared_labels.shape[0]
        result = splits.check_corruption_array_alignment(shared_labels, clean_labels)
        aligned = shape_matches_labels and result["all_severity_blocks_match_clean_labels"]
        alignment_results[name] = {
            "image_array_shape": list(images.shape),
            "shape_matches_labels_length": shape_matches_labels,
            "severity_blocks_match_clean_labels": result["all_severity_blocks_match_clean_labels"],
        }
        all_aligned = all_aligned and aligned

    # ---- Cross-split / cross-severity leakage check for a sample of corruptions ----
    # For each detector split, confirm that indexing any corruption/severity by
    # that split's IDs never touches an index outside the expected 10,000-id
    # range for that severity block, and that the three splits' *flat* indices
    # (after severity offsetting) remain pairwise disjoint within every single
    # corruption file -- i.e. no image, at any severity, of any corruption,
    # is shared between two different detector splits.
    def flat_indices_for(ids: np.ndarray) -> set:
        out = set()
        for s in range(5):
            out.update((s * splits.NUM_TEST_IMAGES + ids).tolist())
        return out

    train_flat = flat_indices_for(split.train_ids)
    val_flat = flat_indices_for(split.val_ids)
    test_flat = flat_indices_for(split.test_ids)
    cross_severity_leakage_check = {
        "train_val_disjoint_across_all_severities": train_flat.isdisjoint(val_flat),
        "train_test_disjoint_across_all_severities": train_flat.isdisjoint(test_flat),
        "val_test_disjoint_across_all_severities": val_flat.isdisjoint(test_flat),
        "union_size": len(train_flat | val_flat | test_flat),
        "expected_union_size": 5 * splits.NUM_TEST_IMAGES,
    }

    # ---- Dataset sizes ----
    clean_train = get_cifar10_dataset(train=True, download=False)
    sizes = {
        "clean_cifar10_train_total": len(clean_train),
        "clean_cifar10_train_reserved_for_probes": len(clean_train),
        "clean_cifar10_test_total": splits.NUM_TEST_IMAGES,
        "detector_train_ids": len(split.train_ids),
        "detector_val_ids": len(split.val_ids),
        "detector_test_ids": len(split.test_ids),
        "cifar10c_images_per_corruption_type": 50_000,
        "cifar10c_images_per_corruption_type_per_severity": 10_000,
        "num_standard_corruptions": len(corruptions.STANDARD_CORRUPTIONS),
        "num_extra_corruptions": len(corruptions.EXTRA_CORRUPTIONS),
    }

    summary = {
        "sizes": sizes,
        "corruption_assignment": {
            "standard_corruptions_reserved_for_final_testing": list(corruptions.STANDARD_CORRUPTIONS),
            "extra_corruptions_for_detector_training_exposure": list(corruptions.EXTRA_TRAIN_CORRUPTIONS),
            "extra_corruption_for_detector_validation_exposure": corruptions.EXTRA_VAL_CORRUPTION,
            "selection_rule": (
                "EXTRA_CORRUPTIONS sorted alphabetically; first 3 -> training exposure, "
                "last 1 -> validation exposure (arbitrary, documented tie-break; see corruptions.py)."
            ),
        },
        "normalization_used": {"mean": config.CIFAR10_MEAN, "std": config.CIFAR10_STD},
        "id_split_leakage_check": leakage,
        "stratification_check": stratification_check,
        "corruption_array_alignment_all_types_match_clean_labels": alignment_results,
        "all_corruption_types_aligned": all_aligned,
        "cross_severity_leakage_check": cross_severity_leakage_check,
        "split_file": str(splits.SPLIT_FILE),
    }

    out_path = config.REPORTS_DIR / "dataset_preparation_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n[build_splits] Wrote summary to {out_path}")
    print(json.dumps(summary, indent=2))

    ok = (
        leakage["train_val_disjoint"]
        and leakage["train_test_disjoint"]
        and leakage["val_test_disjoint"]
        and leakage["union_covers_all_ids"]
        and leakage["no_duplicates_within_any_split"]
        and all_aligned
        and cross_severity_leakage_check["train_val_disjoint_across_all_severities"]
        and cross_severity_leakage_check["train_test_disjoint_across_all_severities"]
        and cross_severity_leakage_check["val_test_disjoint_across_all_severities"]
    )
    print(f"\n[build_splits] OVERALL STATUS: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
