#!/usr/bin/env bash
#SBATCH --job-name=skin-2nodes
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --output=/home/cluster/cloud_workspace/logs/%x_%j.out
#SBATCH --error=/home/cluster/cloud_workspace/logs/%x_%j.err

set -euo pipefail
cp -f "$(pwd)/src/train_skin_ddp.py" /home/cluster/cloud_workspace/src/ 2>/dev/null || true

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500
export NCCL_SOCKET_IFNAME=enp3s0

echo "Running Skin Cancer DenseNet-121 (2-Node DDP) | Master: $MASTER_ADDR:$MASTER_PORT"

# Ensure dataset is downloaded to shared storage once, then staged to local /tmp SSD on both nodes
source /home/cluster/cloud_workspace/.venv/bin/activate
cd /home/cluster/cloud_workspace
python3 -c "from pathlib import Path; from src.train_skin_ddp import prepare_dataset; prepare_dataset(Path('data/skin-cancer'), 0)"

srun bash -c '
    if [ ! -d /tmp/skin-cancer/train ]; then
        echo "[$(hostname)] Staging skin-cancer dataset to local /tmp SSD..."
        mkdir -p /tmp/skin-cancer
        cp -r /home/cluster/cloud_workspace/data/skin-cancer/train /home/cluster/cloud_workspace/data/skin-cancer/test /tmp/skin-cancer/
    fi
    source /home/cluster/cloud_workspace/.venv/bin/activate
    cd /home/cluster/cloud_workspace
    torchrun \
        --nnodes=$SLURM_NNODES \
        --nproc_per_node=1 \
        --node_rank=$SLURM_PROCID \
        --rdzv_id=$SLURM_JOB_ID \
        --rdzv_backend=c10d \
        --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
        src/train_skin_ddp.py --data-dir /tmp/skin-cancer
'
