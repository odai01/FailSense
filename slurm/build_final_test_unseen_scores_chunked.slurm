#!/bin/bash
#SBATCH --job-name=failsense-final-test-unseen-chunked
#SBATCH --account=gpu-students
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense/.runtime/logs/slurm/%x-%j.out
#SBATCH --error=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense/.runtime/logs/slurm/%x-%j.err

# Chunked, resumable, SCORE-ONLY build of the clean + 15-standard-
# corruption final-test data (228,000 records, ~12MB total output instead
# of the ~135MB full-feature cache that previously hit a storage-quota
# wall). Safe to resubmit: already-valid chunks are skipped.

set -euo pipefail
PROJECT_ROOT=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense
cd "$PROJECT_ROOT"
"$PROJECT_ROOT/.runtime/env/bin/python" "$PROJECT_ROOT/scripts/build_final_test_unseen_scores_chunked.py"
