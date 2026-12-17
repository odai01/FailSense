#!/bin/bash
#SBATCH --job-name=failsense-efficiency-benchmark
#SBATCH --account=gpu-students
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense/.runtime/logs/slurm/%x-%j.out
#SBATCH --error=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense/.runtime/logs/slurm/%x-%j.err

# Unified computational efficiency benchmark. Read-only w.r.t. all existing
# checkpoints/results (loads them, never writes to them). No training, no
# final-test access (uses only existing detector_val image IDs).

set -euo pipefail
PROJECT_ROOT=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense
cd "$PROJECT_ROOT"
"$PROJECT_ROOT/.runtime/env/bin/python" "$PROJECT_ROOT/scripts/run_efficiency_benchmark.py"
