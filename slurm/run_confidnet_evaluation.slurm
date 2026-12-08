#!/bin/bash
#SBATCH --job-name=failsense-eval-confidnet
#SBATCH --account=gpu-students
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense/.runtime/logs/slurm/%x-%j.out
#SBATCH --error=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense/.runtime/logs/slurm/%x-%j.err

# Evaluates the already-trained ConfidNet checkpoint against the 4
# existing baselines on the detector-validation caches, plus a timed
# end-to-end (Model A + ConfidNet) inference comparison. Does not train
# anything -- read-only evaluation of existing artifacts.

set -euo pipefail

PROJECT_ROOT=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense
cd "$PROJECT_ROOT"

"$PROJECT_ROOT/.runtime/env/bin/python" "$PROJECT_ROOT/scripts/run_confidnet_evaluation.py"
