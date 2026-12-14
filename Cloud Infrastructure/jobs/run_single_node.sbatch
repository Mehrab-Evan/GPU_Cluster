#!/usr/bin/env bash
#SBATCH --job-name=single-gpu-job
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Run any command or script on 1 node (1x RTX 3050) from Master:
#   sbatch jobs/run_single_node.sbatch

set -euo pipefail
mkdir -p logs

echo "Running on node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Example: activate shared venv and run your Python script
# source /home/cluster/cloud_workspace/.venv/bin/activate
# python3 /home/cluster/cloud_workspace/your_script.py
