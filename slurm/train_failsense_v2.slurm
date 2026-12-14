#!/bin/bash
#SBATCH --job-name=failsense-train-v2
#SBATCH --account=gpu-students
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense/.runtime/logs/slurm/%x-%j.out
#SBATCH --error=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense/.runtime/logs/slurm/%x-%j.err

# Trains FailSense V2 (MCP-anchored residual learning) on the existing
# detector_train/detector_val caches -- the same caches used for V1.
# Hyperparameters are predeclared in scripts/train_failsense_v2.py itself,
# identical to V1's. Does not touch FailSense V1's checkpoint or results.

set -euo pipefail

PROJECT_ROOT=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense
cd "$PROJECT_ROOT"

"$PROJECT_ROOT/.runtime/env/bin/python" "$PROJECT_ROOT/scripts/train_failsense_v2.py"
