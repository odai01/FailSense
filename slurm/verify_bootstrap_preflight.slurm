#!/bin/bash
#SBATCH --job-name=failsense-preflight
#SBATCH --account=gpu-students
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense/.runtime/logs/slurm/%x-%j.out
#SBATCH --error=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense/.runtime/logs/slurm/%x-%j.err

# Preflight verification of the paired image-ID-clustered bootstrap, on
# synthetic data and EXISTING validation caches only. Does NOT access the
# reserved detector-test IDs. Required to pass before any final-test cache
# is built.

set -euo pipefail
PROJECT_ROOT=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense
cd "$PROJECT_ROOT"
"$PROJECT_ROOT/.runtime/env/bin/python" "$PROJECT_ROOT/scripts/verify_bootstrap_preflight.py"
