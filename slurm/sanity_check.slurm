#!/bin/bash
#SBATCH --job-name=failsense-modela-sanity
#SBATCH --account=gpu-students
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense/.runtime/logs/slurm/%x-%j.out
#SBATCH --error=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense/.runtime/logs/slurm/%x-%j.err

# Model A sanity check + preprocessing verification.
# Assets (hub repo, checkpoint, CIFAR-10) must already be staged via
# `scripts/download_assets.py` run on a node with internet access (e.g. the
# login node) -- this job itself assumes no network access, matching typical
# compute-node isolation on this cluster.

set -euo pipefail

PROJECT_ROOT=/home/sharifm/teaching/tml-0368-4075/odaiagbaria1/FailSense
cd "$PROJECT_ROOT"

"$PROJECT_ROOT/.runtime/env/bin/python" "$PROJECT_ROOT/scripts/sanity_check.py"
