#!/bin/bash
#SBATCH --job-name=failsense-eval-v1
#SBATCH --account=gpu-students
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense/.runtime/logs/slurm/%x-%j.out
#SBATCH --error=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense/.runtime/logs/slurm/%x-%j.err

# Evaluates the trained FailSense V1 checkpoint against the 5 existing
# methods (MCP, entropy, margin, SDN confusion, ConfidNet) on the
# detector-validation caches, plus HCE analysis and a measured timing
# benchmark. Read-only evaluation of existing artifacts; no training.

set -euo pipefail

PROJECT_ROOT=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense
cd "$PROJECT_ROOT"

"$PROJECT_ROOT/.runtime/env/bin/python" "$PROJECT_ROOT/scripts/run_failsense_v1_evaluation.py"
