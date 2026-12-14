#!/usr/bin/env bash
#SBATCH --job-name=kidney-1node
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --output=/home/cluster/cloud_workspace/logs/%x_%j.out
#SBATCH --error=/home/cluster/cloud_workspace/logs/%x_%j.err

set -euo pipefail
source /home/cluster/cloud_workspace/.venv/bin/activate

echo "Running Kidney DDP (1-Node Baseline) on $(hostname)"
cd /home/cluster/cloud_workspace
python3 src/train_kidney_ddp.py --single-only
