#!/bin/bash
#SBATCH --job-name=failsense-eval-v2
#SBATCH --account=gpu-students
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense/.runtime/logs/slurm/%x-%j.out
#SBATCH --error=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense/.runtime/logs/slurm/%x-%j.err

# Evaluates the trained FailSense V2 checkpoint against FailSense V1 and
# the 5 existing methods on the detector-validation cache AND the
# diagnostic seen-corruption cache, plus HCE analysis and the residual
# magnitude/direction analysis. Read-only evaluation of existing
# artifacts; no training, no final-test access, no overwriting.

set -euo pipefail

PROJECT_ROOT=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense
cd "$PROJECT_ROOT"

"$PROJECT_ROOT/.runtime/env/bin/python" "$PROJECT_ROOT/scripts/run_failsense_v2_evaluation.py"
