#!/bin/bash
#SBATCH --job-name=failsense-generalization-diagnostics
#SBATCH --account=gpu-students
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense/.runtime/logs/slurm/%x-%j.out
#SBATCH --error=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense/.runtime/logs/slurm/%x-%j.err

# Diagnostic investigation of FailSense V1's generalization problem.
# Read-only: reuses existing frozen checkpoints and caches (including the
# new diagnostic seen-corruption cache). No retraining, no architecture
# changes, no ablations, no overwriting of existing results.

set -euo pipefail

PROJECT_ROOT=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense
cd "$PROJECT_ROOT"

"$PROJECT_ROOT/.runtime/env/bin/python" "$PROJECT_ROOT/scripts/investigate_failsense_generalization.py"
