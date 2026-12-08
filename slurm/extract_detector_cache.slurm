#!/bin/bash
#SBATCH --job-name=failsense-extract-detector-cache
#SBATCH --account=gpu-students
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense/.runtime/logs/slurm/%x-%j.out
#SBATCH --error=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense/.runtime/logs/slurm/%x-%j.err

# Extracts + caches the detector-train (80,000) and detector-val (12,000)
# pools: pooled features, final logits, probe logits, labels, failure
# labels, image IDs, corruption types, severities. Model A + both probes
# stay frozen. detector-test and the 15 standard corruptions are never
# touched (enforced by assertions in the script itself).

set -euo pipefail

PROJECT_ROOT=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense
cd "$PROJECT_ROOT"

"$PROJECT_ROOT/.runtime/env/bin/python" "$PROJECT_ROOT/scripts/extract_detector_cache.py"
