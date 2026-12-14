#!/usr/bin/env bash
#SBATCH --job-name=cifar100-1node
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --output=/home/cluster/cloud_workspace/logs/%x_%j.out
#SBATCH --error=/home/cluster/cloud_workspace/logs/%x_%j.err

set -euo pipefail
source /home/cluster/cloud_workspace/.venv/bin/activate

echo "Running CIFAR-100 ResNet50 Benchmark (1-Node) on $(hostname)"
cd /home/cluster/cloud_workspace
python3 src/resnet50_cifar100_benchmark.py --batch-size 128 --grad-accum 16 --amp
