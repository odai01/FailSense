#!/bin/bash
#SBATCH --job-name=failsense-final-test-eval
#SBATCH --account=gpu-students
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense/.runtime/logs/slurm/%x-%j.out
#SBATCH --error=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense/.runtime/logs/slurm/%x-%j.err

# FINAL HELD-OUT TEST EVALUATION. Single, one-shot pass. Requires both
# final-test caches (build_final_test_cache.slurm,
# build_final_test_seen_corruption_cache.slurm) to have already completed.
# No retraining, no model selection, no checkpoint changes.

set -euo pipefail
PROJECT_ROOT=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense
cd "$PROJECT_ROOT"
"$PROJECT_ROOT/.runtime/env/bin/python" "$PROJECT_ROOT/scripts/run_final_test_evaluation.py"
