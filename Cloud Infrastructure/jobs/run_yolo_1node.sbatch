#!/usr/bin/env bash
#SBATCH --job-name=yolo-1node
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --output=/home/cluster/cloud_workspace/logs/%x_%j.out
#SBATCH --error=/home/cluster/cloud_workspace/logs/%x_%j.err

set -euo pipefail
source /home/cluster/cloud_workspace/.venv/bin/activate
pip install -q ultralytics pyyaml
cp -f "$(pwd)/src/train_yolo_ddp.py" /home/cluster/cloud_workspace/src/ 2>/dev/null || true

echo "Running YOLO11 Benchmark (1-Node) on $(hostname)"
cd /home/cluster/cloud_workspace
python3 src/train_yolo_ddp.py --single-only --amp --batch-size 16
