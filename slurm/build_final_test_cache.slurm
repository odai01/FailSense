#!/bin/bash
#SBATCH --job-name=failsense-final-test-cache
#SBATCH --account=gpu-students
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense/.runtime/logs/slurm/%x-%j.out
#SBATCH --error=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense/.runtime/logs/slurm/%x-%j.err

# FIRST-EVER access of the reserved detector-test image IDs in this
# project. Builds detector_test_cache.npz (clean + 15 STANDARD_CORRUPTIONS
# x 5 severities, 228,000 records). Pure frozen-model inference.

set -euo pipefail
PROJECT_ROOT=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense
cd "$PROJECT_ROOT"

# This job previously failed with "OSError: Disk quota exceeded" during
# np.savez's zipfile close(), on a SEPARATE, already-full 10GB home-fs
# quota (unrelated to this project's storage, which has ample space) --
# almost certainly because the cluster's batch-job environment points
# TMPDIR at that quota'd home directory. Force it to a location inside
# this project's own (large-quota) storage so no temp spill ever lands
# there.
export TMPDIR="$PROJECT_ROOT/.runtime/tmp"
mkdir -p "$TMPDIR"

"$PROJECT_ROOT/.runtime/env/bin/python" "$PROJECT_ROOT/scripts/build_final_test_cache.py"
