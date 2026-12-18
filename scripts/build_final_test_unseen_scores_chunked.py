#!/usr/bin/env python
"""Final held-out test, CLEAN + UNSEEN-corruption data: chunked, resumable,
SCORE-ONLY build. Replaces the earlier build_final_test_cache.py, which
tried to save one large (~135MB) raw-feature cache and repeatedly hit a
storage-quota wall during the write. This version:

  - Processes one chunk at a time: "clean" (3,000 records), then each of
    the 15 STANDARD_CORRUPTIONS separately (15,000 records each: 5
    severities x 3,000 test IDs) -- 16 chunks, 228,000 records total.
  - For each chunk: extract raw features via the UNCHANGED
    detector_cache.extract_detector_cache (same float32 GPU forward pass,
    same precision as every other cache in this project), score all 11
    methods via the UNCHANGED _final_test_common.compute_all_method_scores,
    then discard the raw features and persist ONLY the per-method scores
    + (image_id, failure_label, corruption_code, severity) -- ~51
    bytes/record instead of ~594, i.e. ~765KB per corruption-type chunk
    and ~153KB for clean, ~11.6MB total instead of ~135MB.
  - RESUMABLE: before processing a chunk, checks whether its output file
    already exists and passes an integrity check; if so, skips it. Safe to
    re-run after an interruption or a storage-quota failure without
    redoing completed chunks or risking further writes beyond what's
    needed.
  - This exact pipeline (extract -> score -> discard raw features ->
    reassemble) was verified equivalent (scores within 5e-5, AUROC within
    1e-5) to the original full-cache pipeline on detector_val/detector_train
    by scripts/verify_chunked_scoring_equivalence.py, which must pass
    before this script is run.

Writes 16 small files under .runtime/detector_cache/final_test_unseen_chunks/.
Does NOT touch detector_train_cache.npz, detector_val_cache.npz,
diagnostic_seen_corruption_val_cache.npz, or the preserved, already-valid
diagnostic_seen_corruption_test_cache.npz.
"""
from __future__ import annotations

import datetime
import json
import platform
from pathlib import Path

import _bootstrap  # noqa: F401

import torch

from failsense import config, corruptions, detector_cache, splits
from failsense.detector_pool import build_pool_records
from failsense.model import load_model_a
from failsense.probes import load_checkpoint as load_probe_checkpoint

import _final_test_common as ftc

CHUNKS_DIR = config.RUNTIME_DIR / "detector_cache" / "final_test_unseen_chunks"
UNSEEN_CORRUPTIONS = corruptions.STANDARD_CORRUPTIONS  # 15, reserved for final testing
EXCLUDED_CORRUPTION = "speckle_noise"


def chunk_spec(name: str):
    """('clean', None) or (corruption_name, corruption_name)."""
    return (name, None if name == "clean" else name)


def main() -> int:
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[build_final_test_unseen_scores_chunked] device = {device}")

    split = splits.load_split()
    test_id_set = set(split.test_ids.tolist())
    train_id_set = set(split.train_ids.tolist())
    val_id_set = set(split.val_ids.tolist())
    print(f"[build_final_test_unseen_scores_chunked] Using the reserved detector-test image IDs "
          f"(n={len(split.test_ids)}, seed={split.seed}).")

    artifacts = ftc.FrozenArtifacts(device)
    model = load_model_a(device=device)
    probe1 = load_probe_checkpoint("layer1", device=device)
    probe2 = load_probe_checkpoint("layer2", device=device)
    assert all(not p.requires_grad for p in model.backbone.parameters())
    print("[build_final_test_unseen_scores_chunked] Model A + probes + all 11 frozen scorers loaded.")

    chunk_names = ["clean"] + list(UNSEEN_CORRUPTIONS)
    expected_counts = {"clean": 3_000}
    for name in UNSEEN_CORRUPTIONS:
        expected_counts[name] = 5 * 3_000

    results = {}
    for name in chunk_names:
        out_path = CHUNKS_DIR / f"{name}.npz"
        if out_path.exists():
            check = ftc.verify_scores_only_chunk_integrity(out_path, expected_counts[name])
            if check["passed"]:
                print(f"[build_final_test_unseen_scores_chunked] SKIP '{name}': already exists and verified valid.")
                results[name] = {"status": "skipped_already_valid", "check": check}
                continue
            else:
                print(f"[build_final_test_unseen_scores_chunked] '{name}' exists but failed integrity check "
                      f"({check}) -- rebuilding.")

        _label, corr_name = chunk_spec(name)
        if corr_name is None:
            records = build_pool_records(split.test_ids, [], severities=(1, 2, 3, 4, 5), include_clean=True)
        else:
            assert corr_name != EXCLUDED_CORRUPTION
            records = build_pool_records(split.test_ids, [corr_name], severities=(1, 2, 3, 4, 5), include_clean=False)

        assert len(records) == expected_counts[name], f"{name}: expected {expected_counts[name]}, got {len(records)}"
        ids_used = {r.image_id for r in records}
        assert ids_used == test_id_set, f"{name}: must use exactly the reserved test IDs"
        assert ids_used.isdisjoint(train_id_set) and ids_used.isdisjoint(val_id_set)

        result = detector_cache.extract_detector_cache(model, probe1, probe2, device, records)
        raw_scores = ftc.compute_all_method_scores(result, artifacts)
        chunk = ftc.ScoresOnlyData(
            scores={m: raw_scores[m] for m in ftc.ALL_METHODS},
            failure_labels=result.failure_labels, image_ids=result.image_ids,
            corruption_codes=result.corruption_codes, severities=result.severities,
        )
        ftc.save_scores_only_chunk(out_path, chunk)
        check = ftc.verify_scores_only_chunk_integrity(out_path, expected_counts[name])
        assert check["passed"], f"'{name}' failed integrity check immediately after writing: {check}"
        print(f"[build_final_test_unseen_scores_chunked] BUILT '{name}': {result.num_records} records, "
              f"extraction {result.wall_time_seconds:.2f}s, file size {out_path.stat().st_size} bytes.")
        results[name] = {
            "status": "built", "num_records": result.num_records,
            "extraction_wall_time_seconds": result.wall_time_seconds,
            "file_size_bytes": out_path.stat().st_size, "check": check,
        }

    total_records = sum(expected_counts.values())
    built_or_valid = sum(1 for r in results.values() if r["status"] in ("built", "skipped_already_valid"))
    print(f"[build_final_test_unseen_scores_chunked] {built_or_valid}/{len(chunk_names)} chunks present and valid "
          f"({total_records} records expected total).")
    assert built_or_valid == len(chunk_names), "Not all chunks are present and valid -- rerun to resume."

    total_size = sum((CHUNKS_DIR / f"{n}.npz").stat().st_size for n in chunk_names)
    provenance = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "purpose": "FINAL HELD-OUT TEST, clean + unseen-corruption data: chunked, score-only build "
                   "(replaces the earlier full-feature-cache approach that hit a storage-quota wall).",
        "hardware": {"python_version": platform.python_version(), "torch_version": torch.__version__,
                     "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        "chunks_dir": str(CHUNKS_DIR), "chunk_names": chunk_names,
        "total_records": total_records, "total_size_bytes": total_size,
        "excluded_corruption": EXCLUDED_CORRUPTION,
        "equivalence_verification": "scripts/verify_chunked_scoring_equivalence.py "
                                     "(reports/failsense_chunked_scoring_equivalence_summary.json) -- must have passed",
        "chunk_results": results,
    }
    (CHUNKS_DIR / "_provenance.json").write_text(json.dumps(provenance, indent=2))
    print(f"[build_final_test_unseen_scores_chunked] Wrote provenance. Total size: {total_size} bytes "
          f"({total_size/1e6:.2f} MB) across {len(chunk_names)} chunk files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
